#include "gpu_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void *;
using CUdeviceptr = unsigned long long;
using CUstream = void *;
using CUevent = void *;
using CUuuid = struct { char bytes[16]; };

constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult CUDA_ERROR_NOT_READY = 600;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 1;
constexpr unsigned int CU_MEMHOSTREGISTER_PORTABLE = 1;
constexpr int CU_DEVICE_ATTRIBUTE_INTEGRATED = 18;
constexpr int CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31;
constexpr int CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40;
constexpr int CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
constexpr int CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83;

struct CudaApi {
    void * lib = nullptr;
    bool available = false;
    std::string error;

    CUresult (* init)(unsigned int) = nullptr;
    CUresult (* driver_get_version)(int *) = nullptr;
    CUresult (* device_get_count)(int *) = nullptr;
    CUresult (* device_get)(CUdevice *, int) = nullptr;
    CUresult (* device_get_name)(char *, int, CUdevice) = nullptr;
    CUresult (* device_total_mem)(size_t *, CUdevice) = nullptr;
    CUresult (* device_get_attribute)(int *, int, CUdevice) = nullptr;
    CUresult (* device_primary_ctx_retain)(CUcontext *, CUdevice) = nullptr;
    CUresult (* device_primary_ctx_release)(CUdevice) = nullptr;
    CUresult (* ctx_push_current)(CUcontext) = nullptr;
    CUresult (* ctx_pop_current)(CUcontext *) = nullptr;
    CUresult (* ctx_synchronize)(void) = nullptr;
    CUresult (* mem_get_info)(size_t *, size_t *) = nullptr;
    CUresult (* mem_alloc)(CUdeviceptr *, size_t) = nullptr;
    CUresult (* mem_free)(CUdeviceptr) = nullptr;
    CUresult (* mem_alloc_host)(void **, size_t) = nullptr;
    CUresult (* mem_free_host)(void *) = nullptr;
    CUresult (* mem_host_register)(void *, size_t, unsigned int) = nullptr;
    CUresult (* mem_host_unregister)(void *) = nullptr;
    CUresult (* memcpy_htod)(CUdeviceptr, const void *, size_t) = nullptr;
    CUresult (* memcpy_dtoh)(void *, CUdeviceptr, size_t) = nullptr;
    CUresult (* memcpy_dtod)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult (* memcpy_htod_async)(CUdeviceptr, const void *, size_t, CUstream) = nullptr;
    CUresult (* memcpy_dtoh_async)(void *, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (* memcpy_dtod_async)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (* stream_create)(CUstream *, unsigned int) = nullptr;
    CUresult (* stream_create_priority)(CUstream *, unsigned int, int) = nullptr;
    CUresult (* ctx_get_priority_range)(int *, int *) = nullptr;
    CUresult (* stream_destroy)(CUstream) = nullptr;
    CUresult (* stream_synchronize)(CUstream) = nullptr;
    CUresult (* stream_wait_event)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (* event_create)(CUevent *, unsigned int) = nullptr;
    CUresult (* event_destroy)(CUevent) = nullptr;
    CUresult (* event_record)(CUevent, CUstream) = nullptr;
    CUresult (* event_synchronize)(CUevent) = nullptr;
    CUresult (* event_query)(CUevent) = nullptr;
    CUresult (* event_elapsed)(float *, CUevent, CUevent) = nullptr;
    CUresult (* get_error_name)(CUresult, const char **) = nullptr;
    CUresult (* get_error_string)(CUresult, const char **) = nullptr;
    CUresult (* device_can_access_peer)(int *, CUdevice, CUdevice) = nullptr;
    CUresult (* device_get_uuid)(CUuuid *, CUdevice) = nullptr;
    CUresult (* device_get_pci_bus_id)(char *, int, CUdevice) = nullptr;
};

CudaApi load_cuda_api() {
    CudaApi a;
    const char * names[] = {"libcuda.so.1", "libcuda.so"};
    for (const char * name : names) {
        a.lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (a.lib != nullptr) {
            break;
        }
    }
    if (a.lib == nullptr) {
        a.error = "libcuda is not available";
        return a;
    }
    auto load = [&](auto & fn, const char * symbol, bool required = true) {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(a.lib, symbol));
        if (fn == nullptr && required) {
            a.error = std::string("missing CUDA driver symbol: ") + symbol;
        }
    };
    load(a.init, "cuInit");
    load(a.driver_get_version, "cuDriverGetVersion");
    load(a.device_get_count, "cuDeviceGetCount");
    load(a.device_get, "cuDeviceGet");
    load(a.device_get_name, "cuDeviceGetName");
    load(a.device_total_mem, "cuDeviceTotalMem_v2");
    load(a.device_get_attribute, "cuDeviceGetAttribute");
    load(a.device_primary_ctx_retain, "cuDevicePrimaryCtxRetain");
    load(a.device_primary_ctx_release, "cuDevicePrimaryCtxRelease");
    load(a.ctx_push_current, "cuCtxPushCurrent_v2");
    load(a.ctx_pop_current, "cuCtxPopCurrent_v2");
    load(a.ctx_synchronize, "cuCtxSynchronize");
    load(a.mem_get_info, "cuMemGetInfo_v2");
    load(a.mem_alloc, "cuMemAlloc_v2");
    load(a.mem_free, "cuMemFree_v2");
    load(a.mem_alloc_host, "cuMemAllocHost_v2");
    load(a.mem_free_host, "cuMemFreeHost");
    load(a.mem_host_register, "cuMemHostRegister_v2");
    load(a.mem_host_unregister, "cuMemHostUnregister");
    load(a.memcpy_htod, "cuMemcpyHtoD_v2");
    load(a.memcpy_dtoh, "cuMemcpyDtoH_v2");
    load(a.memcpy_dtod, "cuMemcpyDtoD_v2");
    load(a.memcpy_htod_async, "cuMemcpyHtoDAsync_v2");
    load(a.memcpy_dtoh_async, "cuMemcpyDtoHAsync_v2");
    load(a.memcpy_dtod_async, "cuMemcpyDtoDAsync_v2");
    load(a.stream_create, "cuStreamCreate");
    load(a.stream_create_priority, "cuStreamCreateWithPriority", false);
    load(a.ctx_get_priority_range, "cuCtxGetStreamPriorityRange", false);
    load(a.stream_destroy, "cuStreamDestroy_v2");
    load(a.stream_synchronize, "cuStreamSynchronize");
    load(a.stream_wait_event, "cuStreamWaitEvent");
    load(a.event_create, "cuEventCreate");
    load(a.event_destroy, "cuEventDestroy_v2");
    load(a.event_record, "cuEventRecord");
    load(a.event_synchronize, "cuEventSynchronize");
    load(a.event_query, "cuEventQuery");
    load(a.event_elapsed, "cuEventElapsedTime");
    load(a.get_error_name, "cuGetErrorName");
    load(a.get_error_string, "cuGetErrorString");
    load(a.device_can_access_peer, "cuDeviceCanAccessPeer");
    load(a.device_get_uuid, "cuDeviceGetUuid", false);
    load(a.device_get_pci_bus_id, "cuDeviceGetPCIBusId", false);
    if (!a.error.empty()) {
        return a;
    }
    if (a.init(0) != CUDA_SUCCESS) {
        a.error = "cuInit failed";
        return a;
    }
    a.available = true;
    return a;
}

CudaApi & cuda_api() {
    static CudaApi instance = load_cuda_api();
    return instance;
}

thread_local std::string g_last_error;
thread_local int32_t g_last_cuda_result = 0;

int32_t fail(int32_t code, const std::string & message) {
    g_last_error = message;
    g_last_cuda_result = 0;
    return code;
}

int32_t fail_cuda(CUresult rc, int32_t code, const std::string & message) {
    g_last_error = message;
    g_last_cuda_result = static_cast<int32_t>(rc);
    return code;
}

std::string cuda_error_text(CUresult rc) {
    const char * name = nullptr;
    const char * text = nullptr;
    const CudaApi & api = cuda_api();
    if (api.get_error_name != nullptr) {
        api.get_error_name(rc, &name);
    }
    if (api.get_error_string != nullptr) {
        api.get_error_string(rc, &text);
    }
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), "CUDA error %d (%s: %s)", rc,
            name == nullptr ? "unknown" : name, text == nullptr ? "" : text);
    return buffer;
}

int32_t cuda_fail(CUresult rc, const char * operation) {
    int32_t status = FGPU_CUDA_ERROR;
    switch (rc) {
        case 2: status = FGPU_OUT_OF_MEMORY; break;
        case 1: status = FGPU_INVALID_ARGUMENT; break;
        case 3:
        case 201: status = FGPU_DEVICE_NOT_INITIALIZED; break;
        case 101: status = FGPU_DEVICE_UNAVAILABLE; break;
        case 400: status = FGPU_INVALID_ARGUMENT; break;
        case 712: status = FGPU_BUSY; break;
        case 801: status = FGPU_UNSUPPORTED; break;
        default: status = FGPU_CUDA_ERROR; break;
    }
    return fail_cuda(rc, status, std::string(operation) + " failed: " + cuda_error_text(rc));
}

void copy_string(char * destination, size_t size, const std::string & value);

struct SafetyFailure {
    int32_t cause = FGPU_FAILURE_UNKNOWN;
    int32_t source = FGPU_FAILURE_SOURCE_UNKNOWN;
    int32_t status = 0;
    uint64_t fault_epoch = 0;
    uint64_t observed_ns = 0;
    std::string message;

    bool recorded() const { return fault_epoch != 0; }
};

struct SafetyCounters {
    uint64_t failures_observed = 0;
    uint64_t operations_retained = 0;
    uint64_t resources_quarantined = 0;
};

uint64_t next_safety_epoch() {
    static uint64_t counter = 1;
    return counter++;
}

std::string bounded_safety_message(const std::string & text) {
    if (text.size() <= FGPU_FAILURE_MESSAGE_MAX_BYTES) {
        return text;
    }
    size_t end = FGPU_FAILURE_MESSAGE_MAX_BYTES;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) {
        --end;
    }
    return text.substr(0, end);
}

uint64_t wall_time_ns() {
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
}

SafetyFailure make_safety_failure(int32_t cause, int32_t source, int32_t status,
        const std::string & message) {
    SafetyFailure failure;
    failure.cause = cause;
    failure.source = source;
    failure.status = status;
    failure.fault_epoch = next_safety_epoch();
    failure.observed_ns = wall_time_ns();
    failure.message = bounded_safety_message(message);
    return failure;
}

void copy_failure_info(const SafetyFailure & failure, fgpu_failure_info * out) {
    if (out == nullptr) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    out->contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    out->cause = static_cast<uint32_t>(failure.cause);
    out->source = static_cast<uint32_t>(failure.source);
    out->status = failure.status;
    out->fault_epoch = failure.fault_epoch;
    out->observed_ns = failure.observed_ns;
    copy_string(out->message, sizeof(out->message), failure.message);
}

uint64_t now_ns() {
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
}

bool power_of_two(uint64_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

uintptr_t align_up_ptr(uintptr_t value, uintptr_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

uint64_t pointer_alignment(uintptr_t pointer) {
    if (pointer == 0) {
        return 1;
    }
    uint64_t alignment = 1;
    while (alignment < 4096 && (pointer & (alignment * 2 - 1)) == 0) {
        alignment *= 2;
    }
    return alignment;
}

void copy_string(char * destination, size_t size, const std::string & value) {
    if (destination == nullptr || size == 0) {
        return;
    }
    std::snprintf(destination, size, "%s", value.c_str());
}

size_t host_total_memory() {
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || page_size <= 0) {
        return 0;
    }
    return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
}

size_t host_free_memory() {
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || page_size <= 0) {
        return 0;
    }
    return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
}

struct Device {
    uint32_t backend = FGPU_BACKEND_CPU;
    uint32_t ordinal = 0;
    uint32_t kind = FGPU_DEVICE_CPU;
    uint32_t state = FGPU_DEVICE_STATE_INITIALIZED;
    bool initialized = false;
    bool available = false;
    bool healthy = true;
    int cuda_device = -1;
    CUcontext context = nullptr;
    std::string name;
    std::string description;
    std::string uuid;
    std::string pci_bus_id;
    std::string last_error;
    int driver_version = 0;
    uint32_t major = 0;
    uint32_t minor = 0;
    uint64_t capabilities = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t default_stream_id = 0;
    bool quarantined = false;
    uint64_t fault_epoch = 0;
    SafetyFailure safety_failure;
    SafetyCounters safety_counters;
};

struct OpAccess {
    uint64_t operation_id = 0;
    uint64_t stream_id = 0;
    uint64_t stream_seq = 0;
    uint32_t mode = 0; // 1 = read, 2 = write
};

struct Resource {
    uint64_t id = 0;
    uint64_t generation = 1;
    uint32_t device_index = 0;
    uint32_t memory_kind = FGPU_MEMORY_HOST_PAGEABLE;
    uint32_t access = FGPU_ACCESS_READ_WRITE;
    uint32_t ownership = FGPU_OWNED;
    uint64_t byte_length = 0;
    uint64_t alignment = 1;
    void * host_ptr = nullptr;
    void * host_base = nullptr;
    CUdeviceptr device_ptr = 0;
    CUdeviceptr device_base = 0;
    bool host_owned = false;
    bool device_owned = false;
    bool registered_host = false;
    uint32_t active_readers = 0;
    uint32_t active_writers = 0;
    uint32_t lease_readers = 0;
    uint32_t lease_writers = 0;
    std::vector<OpAccess> accesses;
    uint32_t pending_operations = 0;
    uint32_t view_count = 0;
    uint64_t underlying_id = 0;
    uint64_t underlying_generation = 0;
    uint64_t view_offset = 0;
    uint32_t binding_count = 0;
    uint64_t backend_token = 0;
    uint64_t backend_generation = 1;
    uint32_t handle_refs = 1;
    uint32_t job_reservations = 0;
    bool drop_requested = false;
    bool quarantined = false;
    uint64_t quarantine_epoch = 0;
};

struct StreamObj {
    uint64_t id = 0;
    uint64_t generation = 1;
    uint32_t device_index = 0;
    uint32_t kind = FGPU_STREAM_DEFAULT;
    uint32_t state = FGPU_STREAM_LIVE;
    bool is_default = false;
    CUstream native = nullptr;
    uint32_t pending_operations = 0;
    uint64_t local_seq = 0;
    std::map<uint64_t, uint64_t> dependencies;
};

struct EventObj {
    uint64_t id = 0;
    uint32_t device_index = 0;
    CUevent event = nullptr;
    bool recorded = false;
    bool completed = false;
    uint64_t recorded_ns = 0;
    uint64_t snapshot_stream_id = 0;
    uint64_t snapshot_stream_seq = 0;
    std::map<uint64_t, uint64_t> snapshot_dependencies;
    bool has_snapshot = false;
};

struct Operation {
    uint64_t id = 0;
    uint32_t state = 0; // 0 pending, 1 completed, 2 failed
    uint32_t device_index = 0;
    uint32_t direction = 0;
    bool asynchronous = false;
    bool pinned_host = false;
    uint64_t source_resource_id = 0;
    uint64_t source_generation = 0;
    uint64_t dest_resource_id = 0;
    uint64_t dest_generation = 0;
    uint64_t source_underlying_id = 0;
    uint64_t dest_underlying_id = 0;
    uint64_t byte_length = 0;
    uint64_t stream_id = 0;
    uint64_t stream_seq = 0;
    uint64_t submit_ns = 0;
    uint64_t wait_ns = 0;
    uint64_t duration_ns = 0;
    CUevent start_event = nullptr;
    CUevent end_event = nullptr;
    int32_t failure_code = 0;
    std::string failure_message;
    int32_t failure_cause = FGPU_FAILURE_UNKNOWN;
    int32_t failure_source = FGPU_FAILURE_SOURCE_STAGING_RUNTIME;
    uint64_t failure_observed_ns = 0;
    uint64_t fault_epoch = 0;
    bool quarantined = false;
    bool handle_released = false;
};

struct Lease {
    uint64_t id = 0;
    uint64_t resource_id = 0;
    uint64_t resource_generation = 0;
    uint32_t mode = 0;
    uint64_t binding_id = 0;
    uint64_t binding_generation = 0;
    bool active = true;
};

struct Binding {
    uint64_t id = 0;
    uint64_t generation = 1;
    uint64_t resource_id = 0;
    uint64_t resource_generation = 0;
    uint32_t kind = 0;
    uint32_t device_index = 0;
    uint32_t active_leases = 0;
    bool drop_requested = false;
};

struct Runtime {
    uint64_t id = 0;
    bool driver_available = false;
    int driver_version = 0;
    std::string driver_error;
    std::vector<Device> devices;
    std::map<uint64_t, Resource> resources;
    std::map<uint64_t, StreamObj> streams;
    std::map<uint64_t, EventObj> events;
    std::map<uint64_t, Operation> operations;
    std::map<uint64_t, Lease> leases;
    std::map<uint64_t, Binding> bindings;
    uint64_t next_id = 1;
    uint64_t next_binding_generation = 1;
    uint64_t next_backend_token = 1;
    fgpu_runtime_stats stats{};
    uint64_t completed_transfer_bytes = 0;
    uint64_t failed_transfer_bytes = 0;
    uint64_t unknown_transfer_bytes = 0;
    uint64_t fault_epoch = 0;
    SafetyFailure safety_failure;
    SafetyCounters safety_counters;
};

constexpr size_t FGPU_MAX_TRACKED_OPERATIONS = 4096;

std::mutex g_mutex;
std::map<uint64_t, std::unique_ptr<Runtime>> g_runtimes;
uint64_t g_next_runtime = 1;

struct ContextGuard {
    const CudaApi * api = nullptr;
    bool pushed = false;
    CUcontext context = nullptr;
    bool ok = true;
    ContextGuard(Runtime & runtime, uint32_t device_index) {
        if (device_index >= runtime.devices.size()) {
            ok = false;
            return;
        }
        const Device & dev = runtime.devices[device_index];
        if (dev.backend != FGPU_BACKEND_CUDA || !dev.initialized || dev.context == nullptr) {
            return;
        }
        api = &cuda_api();
        if (!api->available) {
            ok = false;
            return;
        }
        CUresult rc = api->ctx_push_current(dev.context);
        if (rc != CUDA_SUCCESS) {
            ok = false;
            return;
        }
        pushed = true;
        context = dev.context;
    }
    ~ContextGuard() {
        if (pushed && api != nullptr && api->ctx_pop_current != nullptr) {
            CUcontext ignored = nullptr;
            api->ctx_pop_current(&ignored);
        }
    }
};

Runtime * find_runtime_locked(uint64_t handle) {
    auto it = g_runtimes.find(handle);
    return it == g_runtimes.end() ? nullptr : it->second.get();
}

Resource * find_resource_locked(Runtime & runtime, uint64_t id, uint64_t generation, int32_t & error) {
    auto it = runtime.resources.find(id);
    if (it == runtime.resources.end()) {
        error = fail(FGPU_NOT_FOUND, "resource id is not live");
        return nullptr;
    }
    if (generation != 0 && it->second.generation != generation) {
        error = fail(FGPU_STALE_GENERATION, "resource generation is stale");
        return nullptr;
    }
    error = FGPU_OK;
    return &it->second;
}

Resource * underlying_of_locked(Runtime & runtime, Resource & resource) {
    if (resource.underlying_id == 0) {
        return &resource;
    }
    auto it = runtime.resources.find(resource.underlying_id);
    if (it == runtime.resources.end() || it->second.generation != resource.underlying_generation) {
        return nullptr;
    }
    return &it->second;
}

void inc_readers(Runtime & runtime, Resource & resource) {
    resource.active_readers++;
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->active_readers++;
        }
    }
}

void dec_readers(Runtime & runtime, Resource & resource) {
    if (resource.active_readers > 0) {
        resource.active_readers--;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->active_readers > 0) {
                owner->active_readers--;
            }
        }
    }
}

void inc_writers(Runtime & runtime, Resource & resource) {
    resource.active_writers++;
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->active_writers++;
        }
    }
}

void dec_writers(Runtime & runtime, Resource & resource) {
    if (resource.active_writers > 0) {
        resource.active_writers--;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->active_writers > 0) {
                owner->active_writers--;
            }
        }
    }
}

constexpr uint32_t OP_ACCESS_READ = 1;
constexpr uint32_t OP_ACCESS_WRITE = 2;

void inc_lease_readers(Runtime & runtime, Resource & resource) {
    inc_readers(runtime, resource);
    resource.lease_readers++;
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->lease_readers++;
        }
    }
}

void dec_lease_readers(Runtime & runtime, Resource & resource) {
    dec_readers(runtime, resource);
    if (resource.lease_readers > 0) {
        resource.lease_readers--;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->lease_readers > 0) {
                owner->lease_readers--;
            }
        }
    }
}

void inc_lease_writers(Runtime & runtime, Resource & resource) {
    inc_writers(runtime, resource);
    resource.lease_writers++;
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->lease_writers++;
        }
    }
}

void dec_lease_writers(Runtime & runtime, Resource & resource) {
    dec_writers(runtime, resource);
    if (resource.lease_writers > 0) {
        resource.lease_writers--;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->lease_writers > 0) {
                owner->lease_writers--;
            }
        }
    }
}

void add_operation_access(Runtime & runtime, Resource & resource, const OpAccess & access) {
    resource.accesses.push_back(access);
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->accesses.push_back(access);
        }
    }
}

void remove_operation_access(Runtime & runtime, Resource & resource, uint64_t operation_id,
        uint32_t mode) {
    auto erase_one = [&](std::vector<OpAccess> & accesses) {
        for (auto it = accesses.begin(); it != accesses.end(); ++it) {
            if (it->operation_id == operation_id && it->mode == mode) {
                accesses.erase(it);
                return;
            }
        }
    };
    erase_one(resource.accesses);
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            erase_one(owner->accesses);
        }
    }
}

bool operation_access_conflicts(const std::vector<OpAccess> & accesses, uint32_t new_mode,
        uint64_t stream_id, const std::map<uint64_t, uint64_t> & dependencies) {
    for (const OpAccess & access : accesses) {
        bool conflicting_mode = new_mode == OP_ACCESS_WRITE || access.mode == OP_ACCESS_WRITE;
        if (!conflicting_mode) {
            continue;
        }
        if (access.stream_id == stream_id) {
            continue; // same stream executes in submission order
        }
        auto dep = dependencies.find(access.stream_id);
        if (dep != dependencies.end() && access.stream_seq <= dep->second) {
            continue; // stream waited on a fence recorded after this operation
        }
        return true;
    }
    return false;
}

bool lease_conflicts_with_operation(const Resource & resource, uint32_t new_mode) {
    if (new_mode == OP_ACCESS_READ) {
        return resource.lease_writers > 0;
    }
    return resource.lease_readers > 0 || resource.lease_writers > 0;
}

bool can_acquire_operation(Runtime & runtime, Resource & resource, uint32_t mode,
        uint64_t stream_id, const std::map<uint64_t, uint64_t> & dependencies) {
    Resource * owner = underlying_of_locked(runtime, resource);
    if (owner == nullptr) {
        return false;
    }
    if (lease_conflicts_with_operation(resource, mode)) {
        return false;
    }
    if (owner != &resource && lease_conflicts_with_operation(*owner, mode)) {
        return false;
    }
    if (operation_access_conflicts(resource.accesses, mode, stream_id, dependencies)) {
        return false;
    }
    if (owner != &resource &&
        operation_access_conflicts(owner->accesses, mode, stream_id, dependencies)) {
        return false;
    }
    return true;
}

void inc_pending(Runtime & runtime, Resource & resource) {
    resource.pending_operations++;
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            owner->pending_operations++;
        }
    }
}

void dec_pending(Runtime & runtime, Resource & resource) {
    if (resource.pending_operations > 0) {
        resource.pending_operations--;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->pending_operations > 0) {
                owner->pending_operations--;
            }
        }
    }
}

bool can_acquire_read(Runtime & runtime, Resource & resource) {
    if (resource.active_writers > 0) {
        return false;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->active_writers > 0) {
                return false;
            }
        }
    }
    return true;
}

bool can_acquire_write(Runtime & runtime, Resource & resource) {
    if (resource.active_readers > 0 || resource.active_writers > 0) {
        return false;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->active_readers > 0 || owner->active_writers > 0) {
                return false;
            }
        }
    }
    return true;
}

bool resource_active(Runtime & runtime, Resource & resource) {
    if (resource.active_readers > 0 || resource.active_writers > 0 ||
        resource.pending_operations > 0) {
        return true;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->active_readers > 0 || owner->active_writers > 0 ||
                owner->pending_operations > 0) {
                return true;
            }
        }
    }
    return false;
}

bool resource_reserved(Runtime & runtime, Resource & resource) {
    if (resource_active(runtime, resource) || resource.binding_count > 0) {
        return true;
    }
    if (resource.underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(runtime, resource)) {
            if (owner->binding_count > 0) {
                return true;
            }
        }
    }
    return false;
}

bool resource_job_reserved_locked(const Runtime & runtime, const Resource & resource) {
    if (resource.job_reservations > 0) {
        return true;
    }
    if (resource.underlying_id != 0) {
        auto it = runtime.resources.find(resource.underlying_id);
        if (it != runtime.resources.end() &&
            it->second.generation == resource.underlying_generation &&
            it->second.job_reservations > 0) {
            return true;
        }
    }
    return false;
}

struct Resolved {
    Resource * endpoint = nullptr;
    Resource * owner = nullptr;
    void * host_ptr = nullptr;
    CUdeviceptr device_ptr = 0;
    uint32_t memory_kind = 0;
    uint32_t device_index = 0;
    uint32_t access = 0;
    bool host_accessible = false;
    bool device_accessible = false;
};

bool resolve_resource(Runtime & runtime, Resource & resource, Resolved & out, int32_t & error) {
    Resource * owner = underlying_of_locked(runtime, resource);
    if (owner == nullptr) {
        error = fail(FGPU_INVALID_STATE, "resource underlying allocation is unavailable");
        return false;
    }
    out.endpoint = &resource;
    out.owner = owner;
    out.memory_kind = owner->memory_kind;
    out.device_index = owner->device_index;
    out.access = resource.access;
    out.host_accessible = owner->memory_kind == FGPU_MEMORY_HOST_PAGEABLE ||
                          owner->memory_kind == FGPU_MEMORY_HOST_PINNED;
    out.device_accessible = owner->memory_kind == FGPU_MEMORY_DEVICE_LOCAL;
    if (resource.underlying_id != 0) {
        out.device_ptr = owner->device_ptr + resource.view_offset;
        out.host_ptr = nullptr;
    } else {
        out.host_ptr = owner->host_ptr;
        out.device_ptr = owner->device_ptr;
    }
    error = FGPU_OK;
    return true;
}

bool runtime_has_safety_quarantine_locked(const Runtime & runtime);

void record_runtime_quarantine_locked(Runtime & runtime, uint32_t device_index,
        int32_t cause, int32_t source, int32_t status, const std::string & message);

int32_t free_resource_memory(Runtime & runtime, Resource & resource) {
    if (resource.underlying_id != 0) {
        return FGPU_OK;
    }
    if (resource.registered_host) {
        ContextGuard guard(runtime, resource.device_index);
        if (!guard.ok || !cuda_api().available) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "host unregister device context is not available");
        }
        CUresult rc = cuda_api().mem_host_unregister(resource.host_ptr);
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuMemHostUnregister failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(runtime, resource.device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return fail_cuda(rc, FGPU_CUDA_ERROR, message);
        }
        resource.registered_host = false;
        resource.host_ptr = nullptr;
        if (runtime.stats.current_registered_bytes >= resource.byte_length) {
            runtime.stats.current_registered_bytes -= resource.byte_length;
        } else {
            runtime.stats.current_registered_bytes = 0;
        }
        return FGPU_OK;
    }
    if (resource.device_owned) {
        ContextGuard guard(runtime, resource.device_index);
        if (!guard.ok || !cuda_api().available) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "device free context is not available");
        }
        CUresult rc = cuda_api().mem_free(resource.device_base);
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuMemFree failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(runtime, resource.device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return fail_cuda(rc, FGPU_CUDA_ERROR, message);
        }
        resource.device_owned = false;
        resource.device_base = 0;
        runtime.stats.current_owned_bytes -= std::min(runtime.stats.current_owned_bytes, resource.byte_length);
        runtime.stats.current_device_bytes -= std::min(runtime.stats.current_device_bytes, resource.byte_length);
        return FGPU_OK;
    }
    if (resource.host_owned) {
        if (resource.memory_kind == FGPU_MEMORY_HOST_PINNED) {
            ContextGuard guard(runtime, resource.device_index);
            if (!guard.ok || !cuda_api().available) {
                return fail(FGPU_DEVICE_UNAVAILABLE, "pinned host free context is not available");
            }
            CUresult rc = cuda_api().mem_free_host(resource.host_base);
            if (rc != CUDA_SUCCESS) {
                std::string message = "cuMemFreeHost failed: " + cuda_error_text(rc);
                record_runtime_quarantine_locked(runtime, resource.device_index,
                        FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                        static_cast<int32_t>(rc), message);
                return fail_cuda(rc, FGPU_CUDA_ERROR, message);
            }
            resource.host_owned = false;
            resource.host_base = nullptr;
            runtime.stats.current_owned_bytes -= std::min(runtime.stats.current_owned_bytes, resource.byte_length);
            runtime.stats.current_pinned_bytes -= std::min(runtime.stats.current_pinned_bytes, resource.byte_length);
            return FGPU_OK;
        }
        std::free(resource.host_base);
        resource.host_owned = false;
        resource.host_base = nullptr;
        runtime.stats.current_owned_bytes -= std::min(runtime.stats.current_owned_bytes, resource.byte_length);
        runtime.stats.current_pageable_bytes -= std::min(runtime.stats.current_pageable_bytes, resource.byte_length);
        return FGPU_OK;
    }
    return FGPU_OK;
}

bool runtime_has_safety_quarantine_locked(const Runtime & runtime);

void cleanup_deferred_locked(Runtime & runtime) {
    if (runtime_has_safety_quarantine_locked(runtime)) {
        return;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<uint64_t> remove_resources;
        for (auto & entry : runtime.resources) {
            Resource & resource = entry.second;
            if (!resource.drop_requested) {
                continue;
            }
            if (resource.active_readers > 0 || resource.active_writers > 0 ||
                resource.pending_operations > 0 || resource.binding_count > 0) {
                continue;
            }
            if (resource.underlying_id != 0) {
                if (resource.view_count == 0) {
                    remove_resources.push_back(entry.first);
                }
            } else if (resource.view_count == 0 && resource.binding_count == 0) {
                remove_resources.push_back(entry.first);
            }
        }
        bool free_failed = false;
        for (uint64_t id : remove_resources) {
            auto it = runtime.resources.find(id);
            if (it == runtime.resources.end()) {
                continue;
            }
            Resource resource = it->second;
            if (resource.underlying_id != 0) {
                if (Resource * owner = underlying_of_locked(runtime, resource)) {
                    if (owner->view_count > 0) {
                        owner->view_count--;
                    }
                }
                if (resource.byte_length > 0 &&
                    runtime.stats.current_registered_bytes >= resource.byte_length) {
                    runtime.stats.current_registered_bytes -= resource.byte_length;
                } else {
                    runtime.stats.current_registered_bytes = 0;
                }
            } else {
                int32_t free_status = free_resource_memory(runtime, resource);
                if (free_status != FGPU_OK) {
                    free_failed = true;
                    break;
                }
            }
            runtime.stats.releases++;
            runtime.resources.erase(it);
            changed = true;
        }
        if (free_failed || runtime_has_safety_quarantine_locked(runtime)) {
            break;
        }
        std::vector<uint64_t> remove_bindings;
        for (auto & entry : runtime.bindings) {
            Binding & binding = entry.second;
            if (!binding.drop_requested || binding.active_leases > 0) {
                continue;
            }
            auto rit = runtime.resources.find(binding.resource_id);
            if (rit != runtime.resources.end()) {
                if (rit->second.generation != binding.resource_generation) {
                    continue;
                }
                if (resource_active(runtime, rit->second)) {
                    continue;
                }
            }
            remove_bindings.push_back(entry.first);
        }
        for (uint64_t id : remove_bindings) {
            auto it = runtime.bindings.find(id);
            if (it == runtime.bindings.end()) {
                continue;
            }
            auto rit = runtime.resources.find(it->second.resource_id);
            if (rit != runtime.resources.end() &&
                rit->second.generation == it->second.resource_generation &&
                rit->second.binding_count > 0) {
                rit->second.binding_count--;
            }
            runtime.bindings.erase(it);
            runtime.stats.bindings_released++;
            if (runtime.stats.active_bindings > 0) {
                runtime.stats.active_bindings--;
            }
            changed = true;
        }
    }
}

void fill_transfer_report(const Operation & op, fgpu_transfer_report * out) {
    if (out == nullptr) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    out->operation_id = op.id;
    out->source_resource_id = op.source_resource_id;
    out->source_generation = op.source_generation;
    out->destination_resource_id = op.dest_resource_id;
    out->destination_generation = op.dest_generation;
    out->byte_length = op.byte_length;
    out->stream_id = op.stream_id;
    out->submit_ns = op.submit_ns;
    out->wait_ns = op.wait_ns;
    out->duration_ns = op.duration_ns;
    out->direction = op.direction;
    out->asynchronous = op.asynchronous ? 1u : 0u;
    out->pinned_host = op.pinned_host ? 1u : 0u;
    out->completed = op.state == 1 ? 1u : 0u;
}

void refresh_runtime_health_locked(Runtime & runtime) {
    uint32_t quarantined_devices = 0;
    uint64_t active_ops = 0;
    for (const auto & entry : runtime.devices) {
        if (entry.quarantined) {
            ++quarantined_devices;
        }
    }
    for (const auto & entry : runtime.operations) {
        if (entry.second.state == 0) {
            ++active_ops;
        }
    }
    (void) quarantined_devices;
    (void) active_ops;
}

bool runtime_has_safety_quarantine_locked(const Runtime & runtime) {
    for (const auto & entry : runtime.devices) {
        if (entry.quarantined) {
            return true;
        }
    }
    for (const auto & entry : runtime.operations) {
        if (entry.second.quarantined) {
            return true;
        }
    }
    return false;
}

bool device_can_accept_work(const Device & dev) {
    return dev.healthy && !dev.quarantined &&
            (dev.backend == FGPU_BACKEND_CPU || dev.initialized);
}

bool device_is_quarantined(const Runtime & runtime, uint32_t device_index) {
    return device_index < runtime.devices.size() &&
            runtime.devices[device_index].quarantined;
}

uint32_t count_quarantined_operations_locked(const Runtime & runtime) {
    uint32_t count = 0;
    for (const auto & entry : runtime.operations) {
        if (entry.second.quarantined) {
            ++count;
        }
    }
    return count;
}

uint32_t count_quarantined_resources_locked(const Runtime & runtime) {
    uint32_t count = 0;
    for (const auto & entry : runtime.resources) {
        if (entry.second.quarantined) {
            ++count;
        }
    }
    return count;
}

uint32_t count_active_operations_locked(const Runtime & runtime) {
    uint32_t count = 0;
    for (const auto & entry : runtime.operations) {
        if (entry.second.state == 0) {
            ++count;
        }
    }
    return count;
}

void record_runtime_quarantine_locked(Runtime & runtime, uint32_t device_index,
        int32_t cause, int32_t source, int32_t status, const std::string & message) {
    SafetyFailure failure = make_safety_failure(cause, source, status, message);
    runtime.fault_epoch = failure.fault_epoch;
    runtime.safety_failure = failure;
    runtime.safety_counters.failures_observed++;
    if (device_index < runtime.devices.size()) {
        Device & dev = runtime.devices[device_index];
        dev.quarantined = true;
        dev.healthy = false;
        dev.available = false;
        dev.state = FGPU_DEVICE_STATE_FAULTED;
        dev.fault_epoch = failure.fault_epoch;
        dev.safety_failure = failure;
        dev.last_error = failure.message;
        dev.safety_counters.failures_observed++;
        for (auto & entry : runtime.resources) {
            Resource & resource = entry.second;
            if (resource.device_index == device_index && !resource.quarantined) {
                resource.quarantined = true;
                resource.quarantine_epoch = failure.fault_epoch;
                dev.safety_counters.resources_quarantined++;
                runtime.safety_counters.resources_quarantined++;
            }
        }
    }
}

void mark_operation_quarantined_locked(Runtime & runtime, Operation & op,
        int32_t cause, int32_t source, int32_t status, const std::string & message) {
    uint32_t device_index = op.device_index;
    std::string bounded = bounded_safety_message(message);
    op.state = 2;
    op.failure_code = status;
    op.failure_message = bounded;
    op.failure_cause = cause;
    op.failure_source = source;
    if (op.failure_observed_ns == 0) {
        op.failure_observed_ns = wall_time_ns();
    }
    if (!op.quarantined) {
        op.quarantined = true;
        op.fault_epoch = runtime.fault_epoch != 0 ? runtime.fault_epoch : next_safety_epoch();
        if (device_index < runtime.devices.size()) {
            runtime.devices[device_index].safety_counters.operations_retained++;
        }
        runtime.safety_counters.operations_retained++;
    }
}

void release_operation_leases_locked(Runtime & runtime, Operation & op) {
    auto src = runtime.resources.find(op.source_resource_id);
    if (src != runtime.resources.end()) {
        dec_readers(runtime, src->second);
        remove_operation_access(runtime, src->second, op.id, OP_ACCESS_READ);
        dec_pending(runtime, src->second);
    }
    auto dst = runtime.resources.find(op.dest_resource_id);
    if (dst != runtime.resources.end()) {
        dec_writers(runtime, dst->second);
        remove_operation_access(runtime, dst->second, op.id, OP_ACCESS_WRITE);
        dec_pending(runtime, dst->second);
    }
}

bool poll_operation_locked(Runtime & runtime, Operation & op) {
    if (op.state != 0) {
        return true;
    }
    if (!op.asynchronous) {
        return false;
    }
    if (op.quarantined || device_is_quarantined(runtime, op.device_index)) {
        if (!op.quarantined) {
            const Device & dev = runtime.devices[op.device_index];
            const SafetyFailure & failure = dev.safety_failure.recorded()
                    ? dev.safety_failure : runtime.safety_failure;
            int32_t cause = failure.recorded() ? failure.cause : FGPU_FAILURE_DEVICE_UNAVAILABLE;
            int32_t source = failure.recorded() ? failure.source
                    : FGPU_FAILURE_SOURCE_STAGING_RUNTIME;
            int32_t status = failure.recorded() ? failure.status : FGPU_DEVICE_UNAVAILABLE;
            std::string message = failure.recorded() ? failure.message
                    : "operation device is quarantined; process restart required";
            mark_operation_quarantined_locked(runtime, op, cause, source, status, message);
            runtime.stats.transfer_failed++;
            runtime.failed_transfer_bytes += op.byte_length;
            return true;
        }
        return false;
    }
    ContextGuard guard(runtime, op.device_index);
    if (!guard.ok) {
        record_runtime_quarantine_locked(runtime, op.device_index,
                FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                FGPU_DEVICE_UNAVAILABLE, "operation device context is not available");
        mark_operation_quarantined_locked(runtime, op,
                FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                FGPU_DEVICE_UNAVAILABLE, "operation device context is not available");
        runtime.stats.transfer_failed++;
        runtime.failed_transfer_bytes += op.byte_length;
        return true;
    }
    CudaApi & api = cuda_api();
    CUresult rc = api.event_query(op.end_event);
    if (rc == CUDA_ERROR_NOT_READY) {
        return false;
    }
    if (rc == CUDA_SUCCESS) {
        float elapsed_ms = 0.0f;
        if (api.event_elapsed != nullptr && op.start_event != nullptr && op.end_event != nullptr) {
            api.event_elapsed(&elapsed_ms, op.start_event, op.end_event);
        }
        op.duration_ns = static_cast<uint64_t>(static_cast<double>(elapsed_ms) * 1e6);
        op.state = 1;
        api.event_destroy(op.start_event);
        api.event_destroy(op.end_event);
        op.start_event = nullptr;
        op.end_event = nullptr;
        auto stream_it = runtime.streams.find(op.stream_id);
        if (stream_it != runtime.streams.end() && stream_it->second.pending_operations > 0) {
            stream_it->second.pending_operations--;
        }
        release_operation_leases_locked(runtime, op);
        runtime.stats.transfer_completed++;
        runtime.completed_transfer_bytes += op.byte_length;
        if (runtime.stats.inflight_operations > 0) {
            runtime.stats.inflight_operations--;
        }
        return true;
    }
    std::string message = "cuEventQuery failed: " + cuda_error_text(rc);
    record_runtime_quarantine_locked(runtime, op.device_index,
            FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
            static_cast<int32_t>(rc), message);
    mark_operation_quarantined_locked(runtime, op,
            FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
            static_cast<int32_t>(rc), message);
    runtime.stats.transfer_failed++;
    runtime.failed_transfer_bytes += op.byte_length;
    return true;
}

void prune_released_operations_locked(Runtime & runtime) {
    if (runtime_has_safety_quarantine_locked(runtime)) {
        return;
    }
    for (auto it = runtime.operations.begin(); it != runtime.operations.end();) {
        const Operation & op = it->second;
        if (op.handle_released && op.state == 1 && !op.quarantined) {
            it = runtime.operations.erase(it);
        } else {
            ++it;
        }
    }
}

void poll_all_locked(Runtime & runtime) {
    std::vector<uint64_t> ids;
    for (auto & entry : runtime.operations) {
        if (entry.second.state == 0) {
            ids.push_back(entry.first);
        }
    }
    bool changed = false;
    for (uint64_t id : ids) {
        auto it = runtime.operations.find(id);
        if (it == runtime.operations.end()) {
            continue;
        }
        if (poll_operation_locked(runtime, it->second)) {
            changed = true;
        }
    }
    if (changed) {
        cleanup_deferred_locked(runtime);
    }
    prune_released_operations_locked(runtime);
}

int32_t query_operation_locked(Runtime & runtime, Operation & op, fgpu_transfer_report * out,
        bool wait, uint64_t * out_wait_ns) {
    if (op.state == 0) {
        if (wait) {
            ContextGuard guard(runtime, op.device_index);
            if (!guard.ok) {
                std::string message = "operation device context is not available";
                record_runtime_quarantine_locked(runtime, op.device_index,
                        FGPU_FAILURE_CONTEXT_UNAVAILABLE,
                        FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                        FGPU_DEVICE_UNAVAILABLE, message);
                mark_operation_quarantined_locked(runtime, op,
                        FGPU_FAILURE_CONTEXT_UNAVAILABLE,
                        FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                        FGPU_DEVICE_UNAVAILABLE, message);
                runtime.stats.transfer_failed++;
                runtime.failed_transfer_bytes += op.byte_length;
                return fail(FGPU_DEVICE_UNAVAILABLE, message);
            }
            if (!op.asynchronous) {
                return fail(FGPU_INVALID_STATE, "synchronous operation is not pending");
            }
            const uint64_t wait_started = now_ns();
            CUresult rc = cuda_api().event_synchronize(op.end_event);
            const uint64_t waited = now_ns() - wait_started;
            if (out_wait_ns != nullptr) {
                *out_wait_ns = waited;
            }
            if (rc != CUDA_SUCCESS) {
                std::string message = "cuEventSynchronize failed: " + cuda_error_text(rc);
                record_runtime_quarantine_locked(runtime, op.device_index,
                        FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                        static_cast<int32_t>(rc), message);
                mark_operation_quarantined_locked(runtime, op,
                        FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                        static_cast<int32_t>(rc), message);
                runtime.stats.transfer_failed++;
                runtime.failed_transfer_bytes += op.byte_length;
                return cuda_fail(rc, "cuEventSynchronize");
            }
            if (!poll_operation_locked(runtime, op) || op.state != 1) {
                return fail(FGPU_INTERNAL, "event synchronized but operation did not complete");
            }
            op.wait_ns = waited;
            cleanup_deferred_locked(runtime);
        } else {
            if (!poll_operation_locked(runtime, op)) {
                fill_transfer_report(op, out);
                return FGPU_PENDING;
            }
            cleanup_deferred_locked(runtime);
        }
    }
    if (op.state == 2) {
        g_last_error = op.failure_message;
        g_last_cuda_result = op.failure_cause == FGPU_FAILURE_CUDA_DRIVER
                ? op.failure_code : 0;
        fill_transfer_report(op, out);
        return op.failure_code != 0 ? FGPU_CUDA_ERROR : FGPU_INTERNAL;
    }
    fill_transfer_report(op, out);
    return FGPU_OK;
}


void refresh_device_memory_locked(Runtime & runtime, uint32_t index, Device & dev) {
    if (dev.backend != FGPU_BACKEND_CUDA || !dev.initialized || dev.context == nullptr) {
        return;
    }
    ContextGuard guard(runtime, index);
    if (!guard.ok) {
        return;
    }
    CudaApi & api = cuda_api();
    if (api.mem_get_info != nullptr) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (api.mem_get_info(&free_bytes, &total_bytes) == CUDA_SUCCESS) {
            dev.free_bytes = free_bytes;
            dev.total_bytes = total_bytes;
        }
    }
}

void fill_device_info(const Runtime & runtime, uint32_t index, const Device & dev, fgpu_device_info * out) {
    std::memset(out, 0, sizeof(*out));
    out->backend = dev.backend;
    out->ordinal = dev.ordinal;
    out->kind = dev.kind;
    out->state = dev.state;
    out->initialized = dev.initialized ? 1u : 0u;
    out->available = dev.available ? 1u : 0u;
    out->healthy = dev.healthy ? 1u : 0u;
    out->total_bytes = dev.total_bytes;
    out->free_bytes = dev.free_bytes;
    out->capabilities = dev.capabilities;
    out->compute_major = dev.major;
    out->compute_minor = dev.minor;
    out->driver_version = runtime.driver_version;
    out->device_index = index;
    copy_string(out->backend_name, sizeof(out->backend_name),
            dev.backend == FGPU_BACKEND_CUDA ? "cuda" : "cpu");
    copy_string(out->name, sizeof(out->name), dev.name);
    copy_string(out->description, sizeof(out->description), dev.description);
    copy_string(out->uuid, sizeof(out->uuid), dev.uuid);
    std::string err = dev.last_error;
    if (err.empty() && dev.backend == FGPU_BACKEND_CUDA && !runtime.driver_available) {
        err = runtime.driver_error;
    }
    copy_string(out->last_error, sizeof(out->last_error), err);
}

int32_t allocation_fail(Runtime & runtime, int32_t code, const std::string & message) {
    runtime.stats.allocation_failures++;
    return fail(code, message);
}

int32_t registration_fail(Runtime & runtime, int32_t code, const std::string & message) {
    runtime.stats.registration_failures++;
    return fail(code, message);
}

int32_t validate_runtime_device(const Runtime & runtime, uint32_t device_index, bool require_initialized,
        bool require_cuda, int32_t & error) {
    if (device_index >= runtime.devices.size()) {
        error = fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
        return error;
    }
    const Device & dev = runtime.devices[device_index];
    if (require_cuda && dev.backend != FGPU_BACKEND_CUDA) {
        error = fail(FGPU_UNSUPPORTED, "operation requires a CUDA device");
        return error;
    }
    if (dev.backend == FGPU_BACKEND_CUDA && !runtime.driver_available) {
        error = fail(FGPU_DEVICE_UNAVAILABLE, "CUDA driver is not available");
        return error;
    }
    if (require_initialized && !dev.initialized) {
        error = fail(FGPU_DEVICE_NOT_INITIALIZED, "device has not been initialized");
        return error;
    }
    if (dev.quarantined) {
        error = fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; process restart required");
        return error;
    }
    if (!dev.available || !dev.healthy) {
        error = fail(FGPU_DEVICE_UNAVAILABLE, "device is unavailable or faulted");
        return error;
    }
    error = FGPU_OK;
    return FGPU_OK;
}

bool bytes_in_bounds(uint64_t offset, uint64_t bytes, uint64_t length) {
    if (bytes == 0) {
        return false;
    }
    if (offset > length || bytes > length - offset) {
        return false;
    }
    return true;
}

} // namespace

extern "C" {

uint32_t fgpu_runtime_contract_version(void) {
    return FGPU_RUNTIME_CONTRACT_VERSION;
}

int32_t fgpu_runtime_create(uint64_t * out_runtime) {
    if (out_runtime == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "runtime output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    std::unique_ptr<Runtime> holder(new Runtime());
    Runtime & runtime = *holder;
    runtime.id = g_next_runtime++;
    runtime.next_id = 1;
    runtime.next_binding_generation = 1;
    runtime.next_backend_token = 1;

    Device cpu;
    cpu.backend = FGPU_BACKEND_CPU;
    cpu.ordinal = 0;
    cpu.kind = FGPU_DEVICE_CPU;
    cpu.state = FGPU_DEVICE_STATE_AVAILABLE;
    cpu.initialized = true;
    cpu.available = true;
    cpu.healthy = true;
    cpu.name = "cpu";
    cpu.description = "virtual host CPU device";
    cpu.capabilities = FGPU_CAP_HOST_PAGEABLE | FGPU_CAP_HOST_TO_HOST;
    cpu.total_bytes = host_total_memory();
    cpu.free_bytes = host_free_memory();
    runtime.devices.push_back(cpu);

    CudaApi & api = cuda_api();
    if (api.available) {
        int version = 0;
        if (api.driver_get_version != nullptr && api.driver_get_version(&version) == CUDA_SUCCESS) {
            runtime.driver_version = version;
        }
        runtime.driver_available = true;
        int count = 0;
        if (api.device_get_count(&count) == CUDA_SUCCESS && count > 0) {
            for (int ordinal = 0; ordinal < count; ++ordinal) {
                CUdevice cu_dev = 0;
                if (api.device_get(&cu_dev, ordinal) != CUDA_SUCCESS) {
                    continue;
                }
                Device dev;
                dev.backend = FGPU_BACKEND_CUDA;
                dev.ordinal = static_cast<uint32_t>(ordinal);
                dev.kind = FGPU_DEVICE_GPU;
                dev.state = FGPU_DEVICE_STATE_DISCOVERED;
                dev.initialized = false;
                dev.available = true;
                dev.healthy = true;
                dev.cuda_device = cu_dev;
                char name[128] = {0};
                if (api.device_get_name(name, sizeof(name), cu_dev) == CUDA_SUCCESS) {
                    dev.name = name;
                } else {
                    dev.name = "CUDA device " + std::to_string(ordinal);
                }
                dev.description = "CUDA driver device " + std::to_string(ordinal);
                size_t total = 0;
                if (api.device_total_mem(&total, cu_dev) == CUDA_SUCCESS) {
                    dev.total_bytes = total;
                }
                auto attr = [&](int attribute, int fallback) -> int {
                    int value = fallback;
                    if (api.device_get_attribute != nullptr &&
                        api.device_get_attribute(&value, attribute, cu_dev) == CUDA_SUCCESS) {
                        return value;
                    }
                    return fallback;
                };
                int integrated = attr(CU_DEVICE_ATTRIBUTE_INTEGRATED, 0);
                int major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0);
                int minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0);
                dev.kind = integrated == 1 ? FGPU_DEVICE_IGPU : FGPU_DEVICE_GPU;
                dev.major = static_cast<uint32_t>(major > 0 ? major : 0);
                dev.minor = static_cast<uint32_t>(minor > 0 ? minor : 0);
                dev.capabilities = FGPU_CAP_HOST_PAGEABLE | FGPU_CAP_HOST_PINNED |
                        FGPU_CAP_DEVICE_MEMORY | FGPU_CAP_ASYNC_TRANSFERS |
                        FGPU_CAP_DEVICE_TO_DEVICE | FGPU_CAP_STREAMS | FGPU_CAP_EVENTS |
                        FGPU_CAP_HOST_REGISTRATION | FGPU_CAP_DEVICE_REGISTRATION |
                        FGPU_CAP_HOST_TO_HOST;
                if (api.device_get_uuid != nullptr) {
                    CUuuid uuid = {};
                    if (api.device_get_uuid(&uuid, cu_dev) == CUDA_SUCCESS) {
                        char buffer[64];
                        int written = 0;
                        for (int i = 0; i < 16 && written + 2 < (int) sizeof(buffer); ++i) {
                            written += std::snprintf(buffer + written, sizeof(buffer) - written,
                                    "%02x", static_cast<unsigned char>(uuid.bytes[i]));
                        }
                        buffer[written] = '\0';
                        dev.uuid = buffer;
                    }
                }
                if (api.device_get_pci_bus_id != nullptr) {
                    char pci_buffer[64] = {0};
                    if (api.device_get_pci_bus_id(pci_buffer, sizeof(pci_buffer), cu_dev) == CUDA_SUCCESS) {
                        dev.pci_bus_id = pci_buffer;
                    }
                }
                runtime.devices.push_back(dev);
            }
        }
    } else {
        runtime.driver_error = api.error;
    }

    StreamObj default_stream;
    default_stream.id = runtime.next_id++;
    default_stream.generation = 1;
    default_stream.device_index = 0;
    default_stream.kind = FGPU_STREAM_DEFAULT;
    default_stream.is_default = true;
    default_stream.state = FGPU_STREAM_LIVE;
    runtime.devices[0].default_stream_id = default_stream.id;
    runtime.streams[default_stream.id] = default_stream;
    runtime.stats.streams_created++;

    uint64_t handle = runtime.id;
    g_runtimes[handle] = std::move(holder);
    *out_runtime = handle;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_runtime_destroy(uint64_t runtime_handle) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_runtimes.find(runtime_handle);
    if (it == g_runtimes.end()) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    Runtime & runtime = *it->second;
    CudaApi & api = cuda_api();

    // Safety preconditions are checked before any destructive action. A
    // quarantined runtime is never destroyed or reset in-process.
    if (runtime_has_safety_quarantine_locked(runtime)) {
        return fail(FGPU_BUSY, "runtime has quarantined operations or resources; process restart required");
    }

    // Phase 1: non-destructive drain/proof. Every CUDA context must synchronize
    // successfully and no operation may remain pending or become quarantined
    // before any event, stream, allocation or context is destroyed.
    for (uint32_t index = 0; index < runtime.devices.size(); ++index) {
        Device & dev = runtime.devices[index];
        if (dev.backend != FGPU_BACKEND_CUDA || !dev.initialized || dev.context == nullptr || !api.available) {
            continue;
        }
        if (api.ctx_push_current == nullptr || api.ctx_synchronize == nullptr || api.ctx_pop_current == nullptr) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "CUDA context synchronization is unavailable");
        }
        CUcontext previous = nullptr;
        CUresult push_rc = api.ctx_push_current(dev.context);
        if (push_rc != CUDA_SUCCESS) {
            return cuda_fail(push_rc, "cuCtxPushCurrent");
        }
        CUresult sync_rc = api.ctx_synchronize();
        CUcontext popped = nullptr;
        api.ctx_pop_current(&popped);
        if (sync_rc != CUDA_SUCCESS) {
            std::string message = "cuCtxSynchronize failed during runtime drain: " + cuda_error_text(sync_rc);
            record_runtime_quarantine_locked(runtime, index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(sync_rc), message);
            return cuda_fail(sync_rc, "cuCtxSynchronize");
        }
    }
    poll_all_locked(runtime);
    if (runtime_has_safety_quarantine_locked(runtime)) {
        return fail(FGPU_BUSY, "runtime drain observed an unproven operation failure; process restart required");
    }
    for (const auto & entry : runtime.operations) {
        if (entry.second.state == 0) {
            return fail(FGPU_BUSY, "runtime still has pending operations; refusing partial destruction");
        }
    }

    // Phase 2: the contexts are proven quiescent; now destroy native objects.
    // Once destruction starts, never leave a live native runtime behind with
    // partially freed CUDA objects. Record the first error, finish what can
    // be finished, erase the runtime handle, and report that error.
    int32_t first_error = FGPU_OK;
    std::string first_error_message;
    auto note_error = [&](int32_t code, const char * message) {
        if (first_error == FGPU_OK) {
            first_error = code;
            first_error_message = message != nullptr ? message : "runtime destroy failed";
        }
    };
    for (uint32_t index = 0; index < runtime.devices.size(); ++index) {
        Device & dev = runtime.devices[index];
        if (dev.backend != FGPU_BACKEND_CUDA || !dev.initialized || dev.context == nullptr || !api.available) {
            continue;
        }
        CUresult push_rc = api.ctx_push_current(dev.context);
        if (push_rc != CUDA_SUCCESS) {
            note_error(FGPU_CUDA_ERROR, "cuCtxPushCurrent failed during runtime destroy");
            continue;
        }
        for (auto & entry : runtime.operations) {
            Operation & op = entry.second;
            if (op.device_index != index) {
                continue;
            }
            if (op.start_event != nullptr) {
                CUresult rc = api.event_destroy(op.start_event);
                if (rc == CUDA_SUCCESS) {
                    op.start_event = nullptr;
                } else {
                    note_error(FGPU_CUDA_ERROR, "cuEventDestroy failed for operation start event");
                }
            }
            if (op.end_event != nullptr) {
                CUresult rc = api.event_destroy(op.end_event);
                if (rc == CUDA_SUCCESS) {
                    op.end_event = nullptr;
                } else {
                    note_error(FGPU_CUDA_ERROR, "cuEventDestroy failed for operation end event");
                }
            }
        }
        for (auto & entry : runtime.events) {
            EventObj & ev = entry.second;
            if (ev.device_index == index && ev.event != nullptr) {
                CUresult rc = api.event_destroy(ev.event);
                if (rc == CUDA_SUCCESS) {
                    ev.event = nullptr;
                } else {
                    note_error(FGPU_CUDA_ERROR, "cuEventDestroy failed during runtime destroy");
                }
            }
        }
        for (auto & entry : runtime.streams) {
            StreamObj & stream = entry.second;
            if (stream.device_index == index && stream.native != nullptr) {
                CUresult rc = api.stream_destroy(stream.native);
                if (rc == CUDA_SUCCESS) {
                    stream.native = nullptr;
                } else {
                    note_error(FGPU_CUDA_ERROR, "cuStreamDestroy failed during runtime destroy");
                }
            }
        }
        for (auto & entry : runtime.resources) {
            Resource & resource = entry.second;
            if (resource.device_index != index || resource.underlying_id != 0) {
                continue;
            }
            int32_t free_status = free_resource_memory(runtime, resource);
            if (free_status != FGPU_OK) {
                note_error(free_status, g_last_error.c_str());
            }
        }
        CUcontext previous = nullptr;
        api.ctx_pop_current(&previous);
    }

    for (uint32_t index = 0; index < runtime.devices.size(); ++index) {
        Device & dev = runtime.devices[index];
        if (dev.backend == FGPU_BACKEND_CUDA && dev.initialized && dev.context != nullptr && api.available) {
            CUresult rc = api.device_primary_ctx_release(dev.cuda_device);
            if (rc == CUDA_SUCCESS) {
                dev.context = nullptr;
                dev.initialized = false;
            } else {
                note_error(FGPU_CUDA_ERROR, "cuDevicePrimaryCtxRelease failed during runtime destroy");
            }
        }
    }

    for (auto & entry : runtime.resources) {
        Resource & resource = entry.second;
        if (resource.underlying_id != 0) {
            continue;
        }
        if (resource.host_owned && resource.memory_kind == FGPU_MEMORY_HOST_PAGEABLE &&
            resource.host_base != nullptr) {
            std::free(resource.host_base);
            resource.host_base = nullptr;
            resource.host_owned = false;
        }
    }

    g_runtimes.erase(it);
    if (first_error != FGPU_OK) {
        g_last_error = first_error_message;
        return first_error;
    }
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_runtime_driver_info(uint64_t runtime_handle, int32_t * out_available, int32_t * out_version) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (out_available != nullptr) {
        *out_available = runtime->driver_available ? 1 : 0;
    }
    if (out_version != nullptr) {
        *out_version = runtime->driver_version;
    }
    return FGPU_OK;
}

int32_t fgpu_runtime_device_count(uint64_t runtime_handle, uint32_t * out_count) {
    if (out_count == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "device count output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out_count = static_cast<uint32_t>(runtime->devices.size());
    return FGPU_OK;
}

int32_t fgpu_runtime_device_info(uint64_t runtime_handle, uint32_t index, fgpu_device_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "device info output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    Device & dev = runtime->devices[index];
    refresh_device_memory_locked(*runtime, index, dev);
    fill_device_info(*runtime, index, dev, out);
    return FGPU_OK;
}

int32_t fgpu_device_pci_bus_id(uint64_t runtime_handle, uint32_t index, char * out, uint64_t size) {
    if (out == nullptr || size == 0) {
        return fail(FGPU_INVALID_ARGUMENT, "PCI bus id output pointer or size is invalid");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    const Device & dev = runtime->devices[index];
    if (dev.backend == FGPU_BACKEND_CUDA && dev.pci_bus_id.empty()) {
        return fail(FGPU_UNSUPPORTED, "PCI bus id is unavailable for this CUDA device");
    }
    copy_string(out, static_cast<size_t>(size), dev.pci_bus_id);
    return FGPU_OK;
}

int32_t fgpu_runtime_initialize_device(uint64_t runtime_handle, uint32_t index, fgpu_device_info * out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime_ptr = find_runtime_locked(runtime_handle);
    if (runtime_ptr == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    Runtime & runtime = *runtime_ptr;
    if (index >= runtime.devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    Device & dev = runtime.devices[index];
    if (dev.quarantined) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; process restart required");
    }
    if (dev.backend == FGPU_BACKEND_CPU) {
        refresh_device_memory_locked(runtime, index, dev);
        if (out != nullptr) {
            fill_device_info(runtime, index, dev, out);
        }
        return FGPU_OK;
    }
    if (!runtime.driver_available) {
        return fail(FGPU_DEVICE_UNAVAILABLE,
                runtime.driver_error.empty() ? "CUDA driver is not available" : runtime.driver_error);
    }
    if (dev.initialized) {
        if (!dev.healthy) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "initialized device is unhealthy; process restart required");
        }
        refresh_device_memory_locked(runtime, index, dev);
        if (out != nullptr) {
            fill_device_info(runtime, index, dev, out);
        }
        return FGPU_OK;
    }
    CudaApi & api = cuda_api();
    if (!api.available) {
        dev.state = FGPU_DEVICE_STATE_UNAVAILABLE;
        dev.available = false;
        dev.healthy = false;
        dev.last_error = "CUDA driver is not available";
        return fail(FGPU_DEVICE_UNAVAILABLE, dev.last_error);
    }
    CUcontext context = nullptr;
    CUresult rc = api.device_primary_ctx_retain(&context, dev.cuda_device);
    if (rc != CUDA_SUCCESS) {
        int32_t status = cuda_fail(rc, "cuDevicePrimaryCtxRetain");
        dev.state = FGPU_DEVICE_STATE_UNAVAILABLE;
        dev.available = false;
        dev.healthy = false;
        dev.last_error = g_last_error;
        return status;
    }
    rc = api.ctx_push_current(context);
    if (rc != CUDA_SUCCESS) {
        api.device_primary_ctx_release(dev.cuda_device);
        int32_t status = cuda_fail(rc, "cuCtxPushCurrent");
        dev.state = FGPU_DEVICE_STATE_UNAVAILABLE;
        dev.available = false;
        dev.healthy = false;
        dev.last_error = g_last_error;
        return status;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (api.mem_get_info(&free_bytes, &total_bytes) == CUDA_SUCCESS) {
        dev.free_bytes = free_bytes;
        dev.total_bytes = total_bytes;
    }
    CUstream default_native = nullptr;
    rc = api.stream_create(&default_native, CU_STREAM_NON_BLOCKING);
    CUcontext popped = nullptr;
    api.ctx_pop_current(&popped);
    if (rc != CUDA_SUCCESS) {
        api.device_primary_ctx_release(dev.cuda_device);
        int32_t status = cuda_fail(rc, "cuStreamCreate");
        dev.state = FGPU_DEVICE_STATE_FAULTED;
        dev.available = false;
        dev.healthy = false;
        dev.last_error = g_last_error;
        return status;
    }
    dev.context = context;
    dev.initialized = true;
    dev.state = FGPU_DEVICE_STATE_AVAILABLE;
    dev.available = true;
    dev.healthy = true;
    dev.last_error.clear();

    StreamObj default_stream;
    default_stream.id = runtime.next_id++;
    default_stream.generation = 1;
    default_stream.device_index = index;
    default_stream.kind = FGPU_STREAM_DEFAULT;
    default_stream.is_default = true;
    default_stream.state = FGPU_STREAM_LIVE;
    default_stream.native = default_native;
    dev.default_stream_id = default_stream.id;
    runtime.streams[default_stream.id] = default_stream;
    runtime.stats.streams_created++;
    if (out != nullptr) {
        fill_device_info(runtime, index, dev, out);
    }
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_runtime_device_memory(uint64_t runtime_handle, uint32_t index,
        uint64_t * out_free, uint64_t * out_total) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(*runtime, index, true, false, error);
    if (error != FGPU_OK) {
        return error;
    }
    Device & dev = runtime->devices[index];
    refresh_device_memory_locked(*runtime, index, dev);
    if (out_free != nullptr) {
        *out_free = dev.free_bytes;
    }
    if (out_total != nullptr) {
        *out_total = dev.total_bytes;
    }
    return FGPU_OK;
}

int32_t fgpu_runtime_can_access_peer(uint64_t runtime_handle, uint32_t a, uint32_t b, uint32_t * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "peer output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (a >= runtime->devices.size() || b >= runtime->devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    const Device & da = runtime->devices[a];
    const Device & db = runtime->devices[b];
    if (da.backend != FGPU_BACKEND_CUDA || db.backend != FGPU_BACKEND_CUDA) {
        return fail(FGPU_UNSUPPORTED, "peer access is only defined between CUDA devices");
    }
    if (!runtime->driver_available) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "CUDA driver is not available");
    }
    CudaApi & api = cuda_api();
    int can = 0;
    CUresult rc = api.device_can_access_peer(&can, da.cuda_device, db.cuda_device);
    if (rc != CUDA_SUCCESS) {
        return cuda_fail(rc, "cuDeviceCanAccessPeer");
    }
    *out = can != 0 ? 1u : 0u;
    return FGPU_OK;
}

int32_t fgpu_runtime_get_stats(uint64_t runtime_handle, fgpu_runtime_stats * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stats output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out = runtime->stats;
    out->driver_version = runtime->driver_version;
    out->driver_available = runtime->driver_available ? 1u : 0u;
    return FGPU_OK;
}

int32_t fgpu_runtime_get_transfer_accounting(uint64_t runtime_handle,
        fgpu_transfer_accounting * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "transfer accounting output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    std::memset(out, 0, sizeof(*out));
    out->submitted_operations = runtime->stats.transfer_requests;
    out->submitted_bytes = runtime->stats.transfer_bytes;
    out->completed_operations = runtime->stats.transfer_completed;
    out->completed_bytes = runtime->completed_transfer_bytes;
    out->failed_operations = runtime->stats.transfer_failed;
    out->failed_bytes = runtime->failed_transfer_bytes;
    out->unknown_bytes = runtime->unknown_transfer_bytes;
    out->inflight_operations = runtime->stats.inflight_operations;
    out->quarantined_operations = count_quarantined_operations_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_runtime_operation_count(uint64_t runtime_handle, uint32_t * out_count) {
    if (out_count == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "operation count output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out_count = static_cast<uint32_t>(runtime->operations.size());
    return FGPU_OK;
}

int32_t fgpu_runtime_resource_count(uint64_t runtime_handle, uint32_t * out_count) {
    if (out_count == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "resource count output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out_count = static_cast<uint32_t>(runtime->resources.size());
    return FGPU_OK;
}

int32_t fgpu_runtime_resource_at(uint64_t runtime_handle, uint32_t index,
        uint64_t * out_id, uint64_t * out_generation) {
    if (out_id == nullptr || out_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "resource enumeration output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->resources.size()) {
        return fail(FGPU_NOT_FOUND, "resource index is out of range");
    }
    auto it = runtime->resources.begin();
    std::advance(it, index);
    *out_id = it->second.id;
    *out_generation = it->second.generation;
    return FGPU_OK;
}

int32_t fgpu_buffer_allocate(uint64_t runtime_handle, uint32_t device_index,
        uint32_t memory_kind, uint64_t bytes, uint64_t alignment, uint32_t access,
        uint64_t * out_id, uint64_t * out_generation) {
    if (out_id == nullptr || out_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "buffer output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime_ptr = find_runtime_locked(runtime_handle);
    if (runtime_ptr == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    Runtime & runtime = *runtime_ptr;
    runtime.stats.allocation_requests++;
    if (device_index >= runtime.devices.size()) {
        return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    Device & dev = runtime.devices[device_index];
    int32_t error = FGPU_OK;
    validate_runtime_device(runtime, device_index, true, false, error);
    if (error != FGPU_OK) {
        runtime.stats.allocation_failures++;
        return error;
    }
    if (access != FGPU_ACCESS_READ_ONLY && access != FGPU_ACCESS_READ_WRITE) {
        return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "invalid buffer access mode");
    }
    if (bytes == 0) {
        return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "allocation size must be non-zero");
    }
    if (alignment == 0 || !power_of_two(alignment) || alignment > (1ULL << 30)) {
        return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "alignment must be a power of two");
    }

    Resource resource;
    resource.id = runtime.next_id++;
    resource.generation = 1;
    resource.device_index = device_index;
    resource.memory_kind = memory_kind;
    resource.access = access;
    resource.ownership = FGPU_OWNED;
    resource.byte_length = bytes;
    resource.alignment = alignment;
    resource.backend_token = runtime.next_backend_token++;
    resource.backend_generation = 1;

    if (memory_kind == FGPU_MEMORY_HOST_PAGEABLE) {
        uint64_t internal_alignment = std::max<uint64_t>(alignment, sizeof(void *));
        void * ptr = nullptr;
        int rc = posix_memalign(&ptr, static_cast<size_t>(internal_alignment), static_cast<size_t>(bytes));
        if (rc != 0 || ptr == nullptr) {
            return allocation_fail(runtime, FGPU_OUT_OF_MEMORY, "pageable host allocation failed");
        }
        resource.host_owned = true;
        resource.host_base = ptr;
        resource.host_ptr = ptr;
        runtime.stats.current_pageable_bytes += bytes;
    } else if (memory_kind == FGPU_MEMORY_HOST_PINNED) {
        if (dev.backend != FGPU_BACKEND_CUDA) {
            return allocation_fail(runtime, FGPU_UNSUPPORTED,
                    "pinned host memory requires a CUDA device");
        }
        if (bytes > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
            return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "pinned allocation size overflow");
        }
        size_t allocation_bytes = static_cast<size_t>(bytes + alignment - 1);
        ContextGuard guard(runtime, device_index);
        if (!guard.ok) {
            return allocation_fail(runtime, FGPU_DEVICE_NOT_INITIALIZED,
                    "CUDA device context is not available for pinned allocation");
        }
        void * raw = nullptr;
        CudaApi & api = cuda_api();
        CUresult rc = api.mem_alloc_host(&raw, allocation_bytes);
        if (rc != CUDA_SUCCESS) {
            runtime.stats.allocation_failures++;
            return cuda_fail(rc, "cuMemAllocHost");
        }
        void * aligned = reinterpret_cast<void *>(
                align_up_ptr(reinterpret_cast<uintptr_t>(raw), static_cast<uintptr_t>(alignment)));
        resource.host_owned = true;
        resource.host_base = raw;
        resource.host_ptr = aligned;
        runtime.stats.current_pinned_bytes += bytes;
    } else if (memory_kind == FGPU_MEMORY_DEVICE_LOCAL) {
        if (dev.backend != FGPU_BACKEND_CUDA) {
            return allocation_fail(runtime, FGPU_UNSUPPORTED,
                    "device memory requires a CUDA device");
        }
        if (bytes > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
            return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "device allocation size overflow");
        }
        size_t allocation_bytes = static_cast<size_t>(bytes + alignment - 1);
        ContextGuard guard(runtime, device_index);
        if (!guard.ok) {
            return allocation_fail(runtime, FGPU_DEVICE_NOT_INITIALIZED,
                    "CUDA device context is not available for device allocation");
        }
        CUdeviceptr raw = 0;
        CudaApi & api = cuda_api();
        CUresult rc = api.mem_alloc(&raw, allocation_bytes);
        if (rc != CUDA_SUCCESS) {
            runtime.stats.allocation_failures++;
            return cuda_fail(rc, "cuMemAlloc");
        }
        CUdeviceptr aligned = static_cast<CUdeviceptr>(
                align_up_u64(static_cast<uint64_t>(raw), alignment));
        resource.device_owned = true;
        resource.device_base = raw;
        resource.device_ptr = aligned;
        runtime.stats.current_device_bytes += bytes;
    } else if (memory_kind == FGPU_MEMORY_PEER_DEVICE) {
        return allocation_fail(runtime, FGPU_UNSUPPORTED,
                "peer device allocations are not supported");
    } else {
        return allocation_fail(runtime, FGPU_INVALID_ARGUMENT, "invalid memory kind");
    }

    runtime.stats.allocation_successes++;
    runtime.stats.current_owned_bytes += bytes;
    runtime.stats.high_water_owned_bytes =
            std::max(runtime.stats.high_water_owned_bytes, runtime.stats.current_owned_bytes);
    uint64_t id = resource.id;
    uint64_t generation = resource.generation;
    runtime.resources[id] = resource;
    *out_id = id;
    *out_generation = generation;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_buffer_register_host(uint64_t runtime_handle, uint32_t device_index,
        const void * ptr, uint64_t bytes, uint32_t access,
        uint64_t * out_id, uint64_t * out_generation) {
    if (out_id == nullptr || out_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "buffer output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime_ptr = find_runtime_locked(runtime_handle);
    if (runtime_ptr == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    Runtime & runtime = *runtime_ptr;
    runtime.stats.registration_requests++;
    if (device_index >= runtime.devices.size()) {
        return registration_fail(runtime, FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    Device & dev = runtime.devices[device_index];
    if (dev.backend != FGPU_BACKEND_CUDA) {
        return registration_fail(runtime, FGPU_UNSUPPORTED,
                "external host registration requires a CUDA device");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(runtime, device_index, true, true, error);
    if (error != FGPU_OK) {
        runtime.stats.registration_failures++;
        return error;
    }
    if (ptr == nullptr) {
        return registration_fail(runtime, FGPU_INVALID_ARGUMENT, "host pointer is null");
    }
    if (bytes == 0) {
        return registration_fail(runtime, FGPU_INVALID_ARGUMENT, "registration size must be non-zero");
    }
    if (access != FGPU_ACCESS_READ_ONLY && access != FGPU_ACCESS_READ_WRITE) {
        return registration_fail(runtime, FGPU_INVALID_ARGUMENT, "invalid buffer access mode");
    }
    ContextGuard guard(runtime, device_index);
    if (!guard.ok) {
        return registration_fail(runtime, FGPU_DEVICE_NOT_INITIALIZED,
                "CUDA device context is not available");
    }
    CudaApi & api = cuda_api();
    CUresult rc = api.mem_host_register(const_cast<void *>(ptr), static_cast<size_t>(bytes),
            CU_MEMHOSTREGISTER_PORTABLE);
    if (rc != CUDA_SUCCESS) {
        runtime.stats.registration_failures++;
        return cuda_fail(rc, "cuMemHostRegister");
    }
    Resource resource;
    resource.id = runtime.next_id++;
    resource.generation = 1;
    resource.device_index = device_index;
    resource.memory_kind = FGPU_MEMORY_HOST_PINNED;
    resource.access = access;
    resource.ownership = FGPU_EXTERNAL_REGISTERED;
    resource.byte_length = bytes;
    resource.alignment = 1;
    resource.host_base = const_cast<void *>(ptr);
    resource.host_ptr = const_cast<void *>(ptr);
    resource.registered_host = true;
    resource.backend_token = runtime.next_backend_token++;
    resource.backend_generation = 1;
    runtime.stats.registration_successes++;
    runtime.stats.current_registered_bytes += bytes;
    runtime.stats.high_water_registered_bytes =
            std::max(runtime.stats.high_water_registered_bytes, runtime.stats.current_registered_bytes);
    uint64_t id = resource.id;
    uint64_t generation = resource.generation;
    runtime.resources[id] = resource;
    *out_id = id;
    *out_generation = generation;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_buffer_register_device_view(uint64_t runtime_handle,
        uint64_t owner_id, uint64_t owner_generation, uint64_t offset, uint64_t bytes,
        uint32_t access, uint64_t * out_id, uint64_t * out_generation) {
    if (out_id == nullptr || out_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "buffer output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime_ptr = find_runtime_locked(runtime_handle);
    if (runtime_ptr == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    Runtime & runtime = *runtime_ptr;
    runtime.stats.registration_requests++;
    if (access != FGPU_ACCESS_READ_ONLY && access != FGPU_ACCESS_READ_WRITE) {
        runtime.stats.registration_failures++;
        return fail(FGPU_INVALID_ARGUMENT, "invalid view access mode");
    }
    auto it = runtime.resources.find(owner_id);
    if (it == runtime.resources.end()) {
        runtime.stats.registration_failures++;
        return fail(FGPU_NOT_FOUND, "owner resource id is not live");
    }
    Resource & owner = it->second;
    if (owner_generation != 0 && owner.generation != owner_generation) {
        runtime.stats.registration_failures++;
        return fail(FGPU_STALE_GENERATION, "owner resource generation is stale");
    }
    if (owner.underlying_id != 0) {
        runtime.stats.registration_failures++;
        return fail(FGPU_INVALID_ARGUMENT, "device views must reference a base allocation");
    }
    if (owner.memory_kind != FGPU_MEMORY_DEVICE_LOCAL) {
        runtime.stats.registration_failures++;
        return fail(FGPU_UNSUPPORTED, "device views require a device-local owner");
    }
    if (owner.drop_requested) {
        runtime.stats.registration_failures++;
        return fail(FGPU_ALREADY_RELEASED, "owner resource is dropping");
    }
    if (owner.handle_refs > 1 || owner.job_reservations > 0 ||
        owner.pending_operations > 0 || !owner.accesses.empty()) {
        runtime.stats.registration_failures++;
        return fail(FGPU_BUSY,
                "owner resource has active retention or transfer operations; view creation refused");
    }
    if (!bytes_in_bounds(offset, bytes, owner.byte_length)) {
        runtime.stats.registration_failures++;
        return fail(FGPU_INVALID_ARGUMENT, "device view is out of bounds");
    }
    if (access == FGPU_ACCESS_READ_WRITE && owner.access != FGPU_ACCESS_READ_WRITE) {
        runtime.stats.registration_failures++;
        return fail(FGPU_INVALID_ARGUMENT, "device view cannot broaden owner access");
    }
    Resource view;
    view.id = runtime.next_id++;
    view.generation = 1;
    view.device_index = owner.device_index;
    view.memory_kind = owner.memory_kind;
    view.access = access;
    view.ownership = FGPU_EXTERNAL_REGISTERED;
    view.byte_length = bytes;
    view.alignment = 1;
    view.device_ptr = owner.device_ptr + offset;
    view.underlying_id = owner.id;
    view.underlying_generation = owner.generation;
    view.view_offset = offset;
    view.backend_token = owner.backend_token;
    view.backend_generation = owner.backend_generation;
    owner.view_count++;
    runtime.stats.registration_successes++;
    runtime.stats.current_registered_bytes += bytes;
    runtime.stats.high_water_registered_bytes =
            std::max(runtime.stats.high_water_registered_bytes, runtime.stats.current_registered_bytes);
    uint64_t id = view.id;
    uint64_t generation = view.generation;
    runtime.resources[id] = view;
    *out_id = id;
    *out_generation = generation;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_buffer_get_info(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        fgpu_buffer_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "buffer info output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    Resource * owner = underlying_of_locked(*runtime, *resource);
    if (owner == nullptr) {
        return fail(FGPU_INVALID_STATE, "resource underlying allocation is unavailable");
    }
    std::memset(out, 0, sizeof(*out));
    out->resource_id = resource->id;
    out->generation = resource->generation;
    out->device_index = resource->device_index;
    out->memory_kind = owner->memory_kind;
    out->access = resource->access;
    out->ownership = resource->ownership;
    out->byte_length = resource->byte_length;
    out->alignment = resource->alignment;
    out->host_accessible = (resource->underlying_id == 0 &&
            (owner->memory_kind == FGPU_MEMORY_HOST_PAGEABLE ||
             owner->memory_kind == FGPU_MEMORY_HOST_PINNED)) ? 1u : 0u;
    out->device_accessible = owner->memory_kind == FGPU_MEMORY_DEVICE_LOCAL ? 1u : 0u;
    out->registered_host = resource->registered_host ? 1u : 0u;
    out->release_deferred = resource->drop_requested ? 1u : 0u;
    out->active_readers = resource->active_readers;
    out->active_writers = resource->active_writers;
    out->pending_operations = resource->pending_operations;
    const bool release_blocked =
            resource->drop_requested ||
            resource->quarantined ||
            device_is_quarantined(*runtime, resource->device_index) ||
            resource->handle_refs > 1 ||
            resource_job_reserved_locked(*runtime, *resource) ||
            (resource->underlying_id == 0 && resource->view_count > 0) ||
            resource_reserved(*runtime, *resource);
    out->release_eligible = release_blocked ? 0u : 1u;
    out->view_count = resource->view_count;
    out->underlying_resource_id = resource->underlying_id;
    out->underlying_generation = resource->underlying_generation;
    out->backend_allocation_id = resource->backend_token;
    out->backend_allocation_generation = resource->backend_generation;
    return FGPU_OK;
}

int32_t fgpu_buffer_host_ptr(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        uint64_t * out_ptr, uint64_t * out_bytes) {
    if (out_ptr == nullptr || out_bytes == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "host pointer output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "buffer is dropping");
    }
    Resource * owner = underlying_of_locked(*runtime, *resource);
    if (owner == nullptr) {
        return fail(FGPU_INVALID_STATE, "resource underlying allocation is unavailable");
    }
    const bool host_kind = owner->memory_kind == FGPU_MEMORY_HOST_PAGEABLE ||
                           owner->memory_kind == FGPU_MEMORY_HOST_PINNED;
    if (resource->underlying_id != 0 || !host_kind || owner->host_ptr == nullptr) {
        return fail(FGPU_NOT_HOST_ACCESSIBLE, "buffer has no direct host pointer");
    }
    *out_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(resource->host_ptr));
    *out_bytes = resource->byte_length;
    return FGPU_OK;
}

int32_t fgpu_buffer_write_host(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        uint64_t offset, const void * data, uint64_t bytes) {
    if (data == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "host write source pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->underlying_id != 0) {
        return fail(FGPU_NOT_HOST_ACCESSIBLE, "device view is not host accessible");
    }
    if (resource->memory_kind != FGPU_MEMORY_HOST_PAGEABLE &&
        resource->memory_kind != FGPU_MEMORY_HOST_PINNED) {
        return fail(FGPU_NOT_HOST_ACCESSIBLE, "buffer is not host accessible");
    }
    if (resource->access != FGPU_ACCESS_READ_WRITE) {
        return fail(FGPU_INVALID_ARGUMENT, "buffer is not writable");
    }
    if (!bytes_in_bounds(offset, bytes, resource->byte_length)) {
        return fail(FGPU_INVALID_ARGUMENT, "host write is out of bounds");
    }
    if (resource_active(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer has active operations or leases");
    }
    if (resource->handle_refs > 1 || resource_job_reserved_locked(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer is retained by an active provider owner");
    }
    std::memcpy(static_cast<char *>(resource->host_ptr) + offset, data, static_cast<size_t>(bytes));
    runtime->stats.host_write_bytes += bytes;
    return FGPU_OK;
}

int32_t fgpu_buffer_read_host(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        uint64_t offset, void * out, uint64_t bytes) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "host read destination pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->underlying_id != 0) {
        return fail(FGPU_NOT_HOST_ACCESSIBLE, "device view is not host accessible");
    }
    if (resource->memory_kind != FGPU_MEMORY_HOST_PAGEABLE &&
        resource->memory_kind != FGPU_MEMORY_HOST_PINNED) {
        return fail(FGPU_NOT_HOST_ACCESSIBLE, "buffer is not host accessible");
    }
    if (!bytes_in_bounds(offset, bytes, resource->byte_length)) {
        return fail(FGPU_INVALID_ARGUMENT, "host read is out of bounds");
    }
    if (resource_active(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer has active operations or leases");
    }
    if (resource->handle_refs > 1 || resource_job_reserved_locked(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer is retained by an active provider owner");
    }
    std::memcpy(out, static_cast<const char *>(resource->host_ptr) + offset, static_cast<size_t>(bytes));
    runtime->stats.host_read_bytes += bytes;
    return FGPU_OK;
}

int32_t fgpu_buffer_device_ptr(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        uint64_t * out_ptr, uint64_t * out_bytes, uint32_t * out_device_index) {
    if (out_ptr == nullptr || out_bytes == nullptr || out_device_index == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "device pointer output is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "buffer is dropping");
    }
    Resolved resolved;
    if (!resolve_resource(*runtime, *resource, resolved, error)) {
        return error;
    }
    if (resolved.memory_kind != FGPU_MEMORY_DEVICE_LOCAL || resolved.device_ptr == 0) {
        return fail(FGPU_NOT_DEVICE_ACCESSIBLE, "buffer is not device-local CUDA memory");
    }
    *out_ptr = static_cast<uint64_t>(resolved.device_ptr);
    *out_bytes = resource->byte_length;
    *out_device_index = resource->device_index;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_buffer_release(uint64_t runtime_handle, uint64_t id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "buffer release is already pending");
    }
    if (resource->quarantined || device_is_quarantined(*runtime, resource->device_index)) {
        return fail(FGPU_BUSY, "buffer is quarantined; process restart required");
    }
    if (resource->underlying_id == 0 && resource->view_count > 0) {
        return fail(FGPU_BUSY, "buffer still owns live device views");
    }
    if (resource->handle_refs > 1 || resource_job_reserved_locked(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer is retained by an active provider owner");
    }
    if (resource_reserved(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer has active operations, leases or bindings");
    }
    if (resource->underlying_id != 0) {
        if (Resource * owner = underlying_of_locked(*runtime, *resource)) {
            if (owner->view_count > 0) {
                owner->view_count--;
            }
        }
        if (resource->byte_length > 0 &&
            runtime->stats.current_registered_bytes >= resource->byte_length) {
            runtime->stats.current_registered_bytes -= resource->byte_length;
        } else {
            runtime->stats.current_registered_bytes = 0;
        }
    } else {
        int32_t free_status = free_resource_memory(*runtime, *resource);
        if (free_status != FGPU_OK) {
            return free_status;
        }
    }
    runtime->resources.erase(id);
    runtime->stats.releases++;
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_buffer_drop(uint64_t runtime_handle, uint64_t id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return FGPU_OK;
    }
    if (resource->handle_refs > 1) {
        resource->handle_refs--;
        return FGPU_OK;
    }
    resource->handle_refs = 0;
    resource->drop_requested = true;
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_buffer_retain(uint64_t runtime_handle, uint64_t id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "resource is dropping");
    }
    if (resource->quarantined || device_is_quarantined(*runtime, resource->device_index) ||
        runtime_has_safety_quarantine_locked(*runtime)) {
        return fail(FGPU_BUSY, "resource is quarantined; process restart required");
    }
    // Exclusive provider-job reservation: the caller must hold the sole live
    // handle, the allocation must be a base buffer without views, and no
    // operations, leases or bindings may already reserve the resource. This
    // check and the acquisition are atomic under g_mutex so concurrent
    // submissions cannot both pass Rust preflight and retain one endpoint.
    if (resource->underlying_id != 0) {
        return fail(FGPU_BUSY, "device views cannot be exclusively retained for a transfer job");
    }
    Resource * owner = underlying_of_locked(*runtime, *resource);
    if (owner == nullptr) {
        return fail(FGPU_INVALID_STATE, "resource underlying allocation is unavailable");
    }
    if (owner->view_count > 0) {
        return fail(FGPU_BUSY, "buffer owns live device views; job retention refused");
    }
    if (resource->handle_refs != 1 || resource->job_reservations > 0) {
        return fail(FGPU_BUSY, "buffer is already retained by an active provider owner");
    }
    if (resource_reserved(*runtime, *resource)) {
        return fail(FGPU_BUSY, "buffer has active operations, leases or bindings");
    }
    if (resource->handle_refs == std::numeric_limits<uint32_t>::max()) {
        return fail(FGPU_BUSY, "buffer handle retention limit reached");
    }
    resource->handle_refs++;
    resource->job_reservations++;
    return FGPU_OK;
}

int32_t fgpu_buffer_release_retained(uint64_t runtime_handle, uint64_t id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->job_reservations == 0) {
        return fail(FGPU_INVALID_STATE, "buffer has no retained job reservation");
    }
    resource->job_reservations--;
    if (resource->handle_refs > 1) {
        resource->handle_refs--;
        return FGPU_OK;
    }
    if (resource->handle_refs == 0) {
        return fail(FGPU_INVALID_STATE, "retained buffer handle reference accounting is invalid");
    }
    resource->handle_refs = 0;
    resource->drop_requested = true;
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

} // extern "C"

namespace {

StreamObj * find_stream_locked(Runtime & runtime, uint64_t stream_id, int32_t & error) {
    auto it = runtime.streams.find(stream_id);
    if (it == runtime.streams.end()) {
        error = fail(FGPU_NOT_FOUND, "stream id is not live");
        return nullptr;
    }
    error = FGPU_OK;
    return &it->second;
}

EventObj * find_event_locked(Runtime & runtime, uint64_t event_id, int32_t & error) {
    auto it = runtime.events.find(event_id);
    if (it == runtime.events.end()) {
        error = fail(FGPU_NOT_FOUND, "event id is not live");
        return nullptr;
    }
    error = FGPU_OK;
    return &it->second;
}

Binding * find_binding_locked(Runtime & runtime, uint64_t binding_id, uint64_t generation, int32_t & error) {
    auto it = runtime.bindings.find(binding_id);
    if (it == runtime.bindings.end()) {
        error = fail(FGPU_NOT_FOUND, "binding id is not live");
        return nullptr;
    }
    if (generation != 0 && it->second.generation != generation) {
        error = fail(FGPU_STALE_GENERATION, "binding generation is stale");
        return nullptr;
    }
    error = FGPU_OK;
    return &it->second;
}

int32_t query_event_locked(Runtime & runtime, EventObj & event, uint32_t & state) {
    if (!event.recorded) {
        event.completed = false;
        state = FGPU_EVENT_NEVER_RECORDED;
        return FGPU_OK;
    }
    if (event.device_index >= runtime.devices.size()) {
        return fail(FGPU_INTERNAL, "event device index is invalid");
    }
    const Device & dev = runtime.devices[event.device_index];
    if (dev.quarantined) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; event query refused");
    }
    if (dev.backend == FGPU_BACKEND_CPU) {
        event.completed = true;
        state = FGPU_EVENT_COMPLETE;
        return FGPU_OK;
    }
    ContextGuard guard(runtime, event.device_index);
    if (!guard.ok) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
    }
    CudaApi & api = cuda_api();
    CUresult rc = api.event_query(event.event);
    if (rc == CUDA_ERROR_NOT_READY) {
        event.completed = false;
        state = FGPU_EVENT_PENDING;
        return FGPU_OK;
    }
    if (rc == CUDA_SUCCESS) {
        event.completed = true;
        state = FGPU_EVENT_COMPLETE;
        poll_all_locked(runtime);
        return FGPU_OK;
    }
    std::string message = "cuEventQuery failed: " + cuda_error_text(rc);
    record_runtime_quarantine_locked(runtime, event.device_index,
            FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
            static_cast<int32_t>(rc), message);
    return cuda_fail(rc, "cuEventQuery");
}

int32_t synchronize_stream_locked(Runtime & runtime, uint64_t stream_id, uint64_t * out_completed,
        uint64_t * out_wait_ns) {
    uint64_t waited_ns = 0;
    uint32_t completed = 0;
    auto it = runtime.streams.find(stream_id);
    if (it == runtime.streams.end()) {
        return fail(FGPU_NOT_FOUND, "stream id is not live");
    }
    StreamObj & stream = it->second;
    if (stream.state != FGPU_STREAM_LIVE) {
        return fail(FGPU_INVALID_STATE, "stream is not live");
    }
    if (stream.device_index >= runtime.devices.size()) {
        return fail(FGPU_INTERNAL, "stream device index is invalid");
    }
    Device & dev = runtime.devices[stream.device_index];
    if (dev.backend == FGPU_BACKEND_CUDA) {
        if (!dev.initialized) {
            return fail(FGPU_DEVICE_NOT_INITIALIZED, "device has not been initialized");
        }
        ContextGuard guard(runtime, stream.device_index);
        if (!guard.ok) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "stream device context is not available");
        }
        CudaApi & api = cuda_api();
        uint32_t before = stream.pending_operations;
        uint64_t start = now_ns();
        CUresult rc = api.stream_synchronize(stream.native);
        waited_ns = now_ns() - start;
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuStreamSynchronize failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(runtime, stream.device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return cuda_fail(rc, "cuStreamSynchronize");
        }
        poll_all_locked(runtime);
        if (runtime_has_safety_quarantine_locked(runtime)) {
            return fail(FGPU_DEVICE_UNAVAILABLE,
                    "stream synchronization observed a quarantined device or operation");
        }
        auto after_it = runtime.streams.find(stream_id);
        uint32_t after = after_it == runtime.streams.end() ? 0 : after_it->second.pending_operations;
        completed = before > after ? before - after : 0;
    } else {
        poll_all_locked(runtime);
    }
    if (out_completed != nullptr) {
        *out_completed = static_cast<uint64_t>(completed);
    }
    if (out_wait_ns != nullptr) {
        *out_wait_ns = waited_ns;
    }
    return FGPU_OK;
}

} // namespace

extern "C" {

int32_t fgpu_stream_create(uint64_t runtime_handle, uint32_t device_index, uint32_t kind,
        uint64_t * out_stream) {
    if (out_stream == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stream output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(*runtime, device_index, true, false, error);
    if (error != FGPU_OK) {
        return error;
    }
    if (kind != FGPU_STREAM_DEFAULT && kind != FGPU_STREAM_COMPUTE &&
        kind != FGPU_STREAM_TRANSFER) {
        return fail(FGPU_INVALID_ARGUMENT, "invalid stream kind");
    }
    StreamObj stream;
    stream.id = runtime->next_id++;
    stream.generation = 1;
    stream.device_index = device_index;
    stream.kind = kind;
    stream.is_default = false;
    stream.state = FGPU_STREAM_LIVE;
    stream.native = nullptr;
    stream.pending_operations = 0;
    Device & dev = runtime->devices[device_index];
    if (dev.backend == FGPU_BACKEND_CUDA) {
        ContextGuard guard(*runtime, device_index);
        if (!guard.ok) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "stream device context is not available");
        }
        CudaApi & api = cuda_api();
        CUresult rc = api.stream_create(&stream.native, CU_STREAM_NON_BLOCKING);
        if (rc != CUDA_SUCCESS) {
            return cuda_fail(rc, "cuStreamCreate");
        }
    }
    uint64_t id = stream.id;
    runtime->streams[id] = stream;
    runtime->stats.streams_created++;
    *out_stream = id;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_runtime_default_stream(uint64_t runtime_handle, uint32_t device_index,
        uint64_t * out_stream) {
    if (out_stream == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stream output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(*runtime, device_index, true, false, error);
    if (error != FGPU_OK) {
        return error;
    }
    uint64_t id = runtime->devices[device_index].default_stream_id;
    if (id == 0) {
        return fail(FGPU_NOT_FOUND, "device has no default stream");
    }
    *out_stream = id;
    return FGPU_OK;
}

int32_t fgpu_stream_get_info(uint64_t runtime_handle, uint64_t stream_id, fgpu_stream_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stream info output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    StreamObj * stream = find_stream_locked(*runtime, stream_id, error);
    if (stream == nullptr) {
        return error;
    }
    std::memset(out, 0, sizeof(*out));
    out->stream_id = stream->id;
    out->generation = stream->generation;
    out->device_index = stream->device_index;
    out->kind = stream->kind;
    out->is_default = stream->is_default ? 1u : 0u;
    out->state = stream->state;
    out->pending_operations = stream->pending_operations;
    return FGPU_OK;
}

int32_t fgpu_stream_synchronize(uint64_t runtime_handle, uint64_t stream_id,
        uint64_t * out_completed, uint64_t * out_wait_ns) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t status = synchronize_stream_locked(*runtime, stream_id, out_completed, out_wait_ns);
    if (status != FGPU_OK) {
        return status;
    }
    return FGPU_OK;
}

int32_t fgpu_stream_release(uint64_t runtime_handle, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->streams.find(stream_id);
    if (it == runtime->streams.end()) {
        return fail(FGPU_NOT_FOUND, "stream id is not live");
    }
    if (it->second.is_default) {
        return fail(FGPU_INVALID_STATE, "default stream cannot be released");
    }
    if (runtime_has_safety_quarantine_locked(*runtime) ||
        (it->second.device_index < runtime->devices.size() &&
         runtime->devices[it->second.device_index].quarantined)) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; stream destruction refused");
    }
    if (it->second.pending_operations > 0) {
        int32_t status = synchronize_stream_locked(*runtime, stream_id, nullptr, nullptr);
        if (status != FGPU_OK) {
            return status;
        }
        it = runtime->streams.find(stream_id);
        if (it == runtime->streams.end()) {
            return fail(FGPU_INTERNAL, "stream disappeared while releasing");
        }
        if (runtime_has_safety_quarantine_locked(*runtime) ||
            (it->second.device_index < runtime->devices.size() &&
             runtime->devices[it->second.device_index].quarantined)) {
            return fail(FGPU_DEVICE_UNAVAILABLE,
                    "device became quarantined during stream release; destruction refused");
        }
    }
    StreamObj stream = it->second;
    if (stream.device_index < runtime->devices.size() &&
        runtime->devices[stream.device_index].backend == FGPU_BACKEND_CUDA &&
        stream.native != nullptr) {
        ContextGuard guard(*runtime, stream.device_index);
        if (!guard.ok) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "stream device context is not available");
        }
        CUresult rc = cuda_api().stream_destroy(stream.native);
        if (rc != CUDA_SUCCESS) {
            return cuda_fail(rc, "cuStreamDestroy");
        }
    }
    runtime->streams.erase(stream_id);
    runtime->stats.streams_destroyed++;
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_runtime_stream_count(uint64_t runtime_handle, uint32_t * out_count) {
    if (out_count == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stream count output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out_count = static_cast<uint32_t>(runtime->streams.size());
    return FGPU_OK;
}

int32_t fgpu_runtime_stream_at(uint64_t runtime_handle, uint32_t index, uint64_t * out_stream) {
    if (out_stream == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "stream enumeration output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->streams.size()) {
        return fail(FGPU_NOT_FOUND, "stream index is out of range");
    }
    auto it = runtime->streams.begin();
    std::advance(it, index);
    *out_stream = it->second.id;
    return FGPU_OK;
}

int32_t fgpu_event_create(uint64_t runtime_handle, uint32_t device_index, uint64_t * out_event) {
    if (out_event == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "event output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(*runtime, device_index, true, false, error);
    if (error != FGPU_OK) {
        return error;
    }
    EventObj event;
    event.id = runtime->next_id++;
    event.device_index = device_index;
    event.event = nullptr;
    event.recorded = false;
    event.completed = false;
    event.recorded_ns = 0;
    Device & dev = runtime->devices[device_index];
    if (dev.backend == FGPU_BACKEND_CUDA) {
        ContextGuard guard(*runtime, device_index);
        if (!guard.ok) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
        }
        CudaApi & api = cuda_api();
        CUresult rc = api.event_create(&event.event, 0);
        if (rc != CUDA_SUCCESS) {
            return cuda_fail(rc, "cuEventCreate");
        }
    }
    uint64_t id = event.id;
    runtime->events[id] = event;
    runtime->stats.events_created++;
    *out_event = id;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_event_record(uint64_t runtime_handle, uint64_t event_id, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    StreamObj * stream = find_stream_locked(*runtime, stream_id, error);
    if (stream == nullptr) {
        return error;
    }
    if (stream->state != FGPU_STREAM_LIVE) {
        return fail(FGPU_INVALID_STATE, "stream is not live");
    }
    if (event->device_index != stream->device_index) {
        return fail(FGPU_INVALID_ARGUMENT, "event and stream belong to different devices");
    }
    if (event->device_index >= runtime->devices.size()) {
        return fail(FGPU_INTERNAL, "event device index is invalid");
    }
    Device & dev = runtime->devices[event->device_index];
    if (dev.quarantined) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; event recording refused");
    }
    if (dev.backend == FGPU_BACKEND_CUDA) {
        ContextGuard guard(*runtime, event->device_index);
        if (!guard.ok) {
            record_runtime_quarantine_locked(*runtime, event->device_index,
                    FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                    FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
            return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
        }
        CudaApi & api = cuda_api();
        CUresult rc = api.event_record(event->event, stream->native);
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuEventRecord failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(*runtime, event->device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return cuda_fail(rc, "cuEventRecord");
        }
        event->recorded = true;
        event->completed = false;
        event->recorded_ns = 0;
    } else {
        event->recorded = true;
        event->completed = true;
        event->recorded_ns = now_ns();
    }
    event->snapshot_stream_id = stream->id;
    event->snapshot_stream_seq = stream->local_seq;
    event->snapshot_dependencies = stream->dependencies;
    event->has_snapshot = true;
    return FGPU_OK;
}

int32_t fgpu_event_stream_wait(uint64_t runtime_handle, uint64_t event_id, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    StreamObj * stream = find_stream_locked(*runtime, stream_id, error);
    if (stream == nullptr) {
        return error;
    }
    if (stream->state != FGPU_STREAM_LIVE) {
        return fail(FGPU_INVALID_STATE, "stream is not live");
    }
    if (!event->recorded) {
        return fail(FGPU_INVALID_STATE, "event has not been recorded");
    }
    if (event->device_index != stream->device_index) {
        return fail(FGPU_INVALID_ARGUMENT, "event and stream belong to different devices");
    }
    if (event->device_index < runtime->devices.size()) {
        Device & dev = runtime->devices[event->device_index];
        if (dev.quarantined) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; stream wait refused");
        }
        if (dev.backend == FGPU_BACKEND_CUDA) {
            ContextGuard guard(*runtime, event->device_index);
            if (!guard.ok) {
                record_runtime_quarantine_locked(*runtime, event->device_index,
                        FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                        FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
                return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
            }
            CUresult rc = cuda_api().stream_wait_event(stream->native, event->event, 0);
            if (rc != CUDA_SUCCESS) {
                std::string message = "cuStreamWaitEvent failed: " + cuda_error_text(rc);
                record_runtime_quarantine_locked(*runtime, event->device_index,
                        FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                        static_cast<int32_t>(rc), message);
                return cuda_fail(rc, "cuStreamWaitEvent");
            }
        }
    }
    if (event->has_snapshot) {
        for (const auto & entry : event->snapshot_dependencies) {
            auto it = stream->dependencies.find(entry.first);
            if (it == stream->dependencies.end() || it->second < entry.second) {
                stream->dependencies[entry.first] = entry.second;
            }
        }
        if (event->snapshot_stream_id != stream->id) {
            auto it = stream->dependencies.find(event->snapshot_stream_id);
            if (it == stream->dependencies.end() ||
                it->second < event->snapshot_stream_seq) {
                stream->dependencies[event->snapshot_stream_id] = event->snapshot_stream_seq;
            }
        }
    }
    return FGPU_OK;
}

int32_t fgpu_event_query(uint64_t runtime_handle, uint64_t event_id, uint32_t * out_state) {
    if (out_state == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "event state output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    uint32_t state = FGPU_EVENT_NEVER_RECORDED;
    int32_t status = query_event_locked(*runtime, *event, state);
    if (status != FGPU_OK) {
        return status;
    }
    *out_state = state;
    return FGPU_OK;
}

int32_t fgpu_event_synchronize(uint64_t runtime_handle, uint64_t event_id, uint64_t * out_wait_ns) {
    uint64_t waited_ns = 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    if (!event->recorded) {
        return fail(FGPU_INVALID_STATE, "event has not been recorded");
    }
    if (event->device_index >= runtime->devices.size()) {
        return fail(FGPU_INTERNAL, "event device index is invalid");
    }
    Device & dev = runtime->devices[event->device_index];
    if (dev.quarantined) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; event synchronization refused");
    }
    if (dev.backend == FGPU_BACKEND_CUDA) {
        ContextGuard guard(*runtime, event->device_index);
        if (!guard.ok) {
            record_runtime_quarantine_locked(*runtime, event->device_index,
                    FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                    FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
            return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
        }
        uint64_t start = now_ns();
        CUresult rc = cuda_api().event_synchronize(event->event);
        waited_ns = now_ns() - start;
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuEventSynchronize failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(*runtime, event->device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return cuda_fail(rc, "cuEventSynchronize");
        }
    }
    event->completed = true;
    poll_all_locked(*runtime);
    cleanup_deferred_locked(*runtime);
    if (out_wait_ns != nullptr) {
        *out_wait_ns = waited_ns;
    }
    return FGPU_OK;
}

int32_t fgpu_event_elapsed_ms(uint64_t runtime_handle, uint64_t start_id, uint64_t end_id,
        double * out_ms) {
    if (out_ms == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "elapsed output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * start = find_event_locked(*runtime, start_id, error);
    if (start == nullptr) {
        return error;
    }
    EventObj * end = find_event_locked(*runtime, end_id, error);
    if (end == nullptr) {
        return error;
    }
    if (start->device_index != end->device_index) {
        return fail(FGPU_INVALID_ARGUMENT, "events belong to different devices");
    }
    if (!start->recorded || !end->recorded) {
        return fail(FGPU_INVALID_STATE, "elapsed time requires recorded events");
    }
    uint32_t start_state = FGPU_EVENT_NEVER_RECORDED;
    uint32_t end_state = FGPU_EVENT_NEVER_RECORDED;
    int32_t status = query_event_locked(*runtime, *start, start_state);
    if (status != FGPU_OK) {
        return status;
    }
    status = query_event_locked(*runtime, *end, end_state);
    if (status != FGPU_OK) {
        return status;
    }
    if (start_state != FGPU_EVENT_COMPLETE || end_state != FGPU_EVENT_COMPLETE) {
        return fail(FGPU_NOT_READY, "events have not completed");
    }
    Device & dev = runtime->devices[start->device_index];
    if (dev.backend == FGPU_BACKEND_CUDA) {
        ContextGuard guard(*runtime, start->device_index);
        if (!guard.ok) {
            return fail(FGPU_DEVICE_UNAVAILABLE, "event device context is not available");
        }
        float ms = 0.0f;
        CUresult rc = cuda_api().event_elapsed(&ms, start->event, end->event);
        if (rc != CUDA_SUCCESS) {
            return cuda_fail(rc, "cuEventElapsedTime");
        }
        *out_ms = static_cast<double>(ms);
    } else {
        if (end->recorded_ns >= start->recorded_ns) {
            *out_ms = static_cast<double>(end->recorded_ns - start->recorded_ns) / 1e6;
        } else {
            *out_ms = 0.0;
        }
    }
    return FGPU_OK;
}

int32_t fgpu_event_get_info(uint64_t runtime_handle, uint64_t event_id, fgpu_event_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "event info output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    uint32_t state = FGPU_EVENT_NEVER_RECORDED;
    int32_t status = query_event_locked(*runtime, *event, state);
    if (status != FGPU_OK) {
        return status;
    }
    std::memset(out, 0, sizeof(*out));
    out->event_id = event->id;
    out->device_index = event->device_index;
    out->recorded = event->recorded ? 1u : 0u;
    out->completed = event->completed ? 1u : 0u;
    return FGPU_OK;
}

int32_t fgpu_event_handle(uint64_t runtime_handle, uint64_t event_id, uint64_t * out_handle) {
    if (out_handle == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "event handle output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    if (event->device_index >= runtime->devices.size()) {
        return fail(FGPU_INTERNAL, "event device index is invalid");
    }
    const Device & dev = runtime->devices[event->device_index];
    if (dev.backend != FGPU_BACKEND_CUDA || event->event == nullptr) {
        return fail(FGPU_UNSUPPORTED, "event has no CUDA driver handle");
    }
    *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(event->event));
    return FGPU_OK;
}

int32_t fgpu_event_mark_externally_recorded(uint64_t runtime_handle, uint64_t event_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    EventObj * event = find_event_locked(*runtime, event_id, error);
    if (event == nullptr) {
        return error;
    }
    if (event->device_index >= runtime->devices.size()) {
        return fail(FGPU_INTERNAL, "event device index is invalid");
    }
    const Device & dev = runtime->devices[event->device_index];
    if (dev.backend != FGPU_BACKEND_CUDA || event->event == nullptr) {
        return fail(FGPU_UNSUPPORTED, "event has no CUDA driver handle");
    }
    // The event was recorded on a stream owned by another runtime (ggml CUDA
    // backend or llama context). Mark it recorded without fabricating R12.0
    // stream dependency snapshots; query/synchronize/wait_on_stream use the
    // real CUevent state from here on.
    event->recorded = true;
    event->completed = false;
    event->recorded_ns = 0;
    event->snapshot_stream_id = 0;
    event->snapshot_stream_seq = 0;
    event->snapshot_dependencies.clear();
    event->has_snapshot = false;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_event_destroy(uint64_t runtime_handle, uint64_t event_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->events.find(event_id);
    if (it == runtime->events.end()) {
        return fail(FGPU_NOT_FOUND, "event id is not live");
    }
    EventObj event = it->second;
    if (event.device_index < runtime->devices.size() &&
        runtime->devices[event.device_index].quarantined) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "device is quarantined; event destruction refused");
    }
    if (event.device_index < runtime->devices.size() &&
        runtime->devices[event.device_index].backend == FGPU_BACKEND_CUDA &&
        event.event != nullptr) {
        ContextGuard guard(*runtime, event.device_index);
        if (!guard.ok) {
            std::string message = "event device context is not available";
            record_runtime_quarantine_locked(*runtime, event.device_index,
                    FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                    FGPU_DEVICE_UNAVAILABLE, message);
            return fail(FGPU_DEVICE_UNAVAILABLE, message);
        }
        CudaApi & api = cuda_api();
        if (event.recorded && !event.completed) {
            CUresult sync_rc = api.event_synchronize(event.event);
            if (sync_rc != CUDA_SUCCESS) {
                std::string message = "cuEventSynchronize failed during event destroy: " +
                        cuda_error_text(sync_rc);
                record_runtime_quarantine_locked(*runtime, event.device_index,
                        FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                        static_cast<int32_t>(sync_rc), message);
                return cuda_fail(sync_rc, "cuEventSynchronize");
            }
            event.completed = true;
        }
        CUresult rc = api.event_destroy(event.event);
        if (rc != CUDA_SUCCESS) {
            std::string message = "cuEventDestroy failed: " + cuda_error_text(rc);
            record_runtime_quarantine_locked(*runtime, event.device_index,
                    FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                    static_cast<int32_t>(rc), message);
            return cuda_fail(rc, "cuEventDestroy");
        }
    }
    runtime->events.erase(it);
    runtime->stats.events_destroyed++;
    return FGPU_OK;
}

} // extern "C"

namespace {

bool is_host_memory_kind(uint32_t kind) {
    return kind == FGPU_MEMORY_HOST_PAGEABLE || kind == FGPU_MEMORY_HOST_PINNED;
}

bool is_device_memory_kind(uint32_t kind) {
    return kind == FGPU_MEMORY_DEVICE_LOCAL;
}

void count_transfer_request(Runtime & runtime, uint32_t direction, uint64_t bytes, bool asynchronous) {
    runtime.stats.transfer_requests++;
    runtime.stats.transfer_bytes += bytes;
    switch (direction) {
        case FGPU_DIRECTION_H2D:
            runtime.stats.h2d_requests++;
            runtime.stats.h2d_bytes += bytes;
            break;
        case FGPU_DIRECTION_D2H:
            runtime.stats.d2h_requests++;
            runtime.stats.d2h_bytes += bytes;
            break;
        case FGPU_DIRECTION_D2D:
            runtime.stats.d2d_requests++;
            runtime.stats.d2d_bytes += bytes;
            break;
        case FGPU_DIRECTION_H2H:
            runtime.stats.h2h_requests++;
            runtime.stats.h2h_bytes += bytes;
            break;
        default:
            break;
    }
    if (asynchronous) {
        runtime.stats.async_transfer_requests++;
    } else {
        runtime.stats.sync_transfer_requests++;
    }
}

int32_t acquire_lease_on_resource_locked(Runtime & runtime, uint64_t resource_id,
        uint64_t resource_generation, uint32_t mode, uint64_t binding_id,
        uint64_t binding_generation, uint64_t * out_lease) {
    if (out_lease == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "lease output pointer is null");
    }
    if (mode != FGPU_LEASE_SHARED_READ && mode != FGPU_LEASE_EXCLUSIVE_WRITE) {
        return fail(FGPU_INVALID_ARGUMENT, "invalid lease mode");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(runtime, resource_id, resource_generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "resource is dropping");
    }
    if (resource->quarantined || device_is_quarantined(runtime, resource->device_index)) {
        return fail(FGPU_BUSY, "resource is quarantined; process restart required");
    }
    if (resource_job_reserved_locked(runtime, *resource)) {
        return fail(FGPU_BUSY, "resource is retained by an active provider job");
    }
    bool allowed = mode == FGPU_LEASE_SHARED_READ
            ? can_acquire_read(runtime, *resource)
            : can_acquire_write(runtime, *resource);
    if (!allowed) {
        return fail(FGPU_BUSY, "resource has conflicting active access");
    }
    Lease lease;
    lease.id = runtime.next_id++;
    lease.resource_id = resource_id;
    lease.resource_generation = resource_generation != 0 ? resource_generation : resource->generation;
    lease.mode = mode;
    lease.binding_id = binding_id;
    lease.binding_generation = binding_generation;
    lease.active = true;
    if (mode == FGPU_LEASE_SHARED_READ) {
        inc_lease_readers(runtime, *resource);
    } else {
        inc_lease_writers(runtime, *resource);
    }
    uint64_t id = lease.id;
    runtime.leases[id] = lease;
    runtime.stats.lease_acquires++;
    runtime.stats.active_leases++;
    *out_lease = id;
    return FGPU_OK;
}

} // namespace

namespace {

int32_t submit_transfer_impl(uint64_t runtime_handle,
        uint64_t source_id, uint64_t source_generation, uint64_t source_offset,
        uint64_t destination_id, uint64_t destination_generation, uint64_t destination_offset,
        uint64_t bytes, uint64_t stream_id,
        uint64_t * out_operation, uint32_t * out_completed, fgpu_transfer_report * out_report,
        bool allow_reserved_endpoints) {
    if (out_operation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "operation output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    poll_all_locked(*runtime);
    if (runtime_has_safety_quarantine_locked(*runtime)) {
        return fail(FGPU_DEVICE_UNAVAILABLE,
                "runtime is quarantined; transfer submission refused");
    }
    if (runtime->operations.size() >= FGPU_MAX_TRACKED_OPERATIONS) {
        return fail(FGPU_BUSY,
                "runtime operation history capacity exceeded; drain or release completed operations");
    }

    auto stream_it = runtime->streams.find(stream_id);
    if (stream_it == runtime->streams.end()) {
        return fail(FGPU_NOT_FOUND, "stream id is not live");
    }
    if (stream_it->second.state != FGPU_STREAM_LIVE) {
        return fail(FGPU_INVALID_STATE, "stream is not live");
    }
    uint32_t stream_device_index = stream_it->second.device_index;
    if (stream_device_index >= runtime->devices.size()) {
        return fail(FGPU_INTERNAL, "stream device index is invalid");
    }
    Device & stream_dev = runtime->devices[stream_device_index];
    if (stream_dev.backend == FGPU_BACKEND_CUDA && !stream_dev.initialized) {
        return fail(FGPU_DEVICE_NOT_INITIALIZED, "device has not been initialized");
    }
    if (!stream_dev.available || !stream_dev.healthy) {
        return fail(FGPU_DEVICE_UNAVAILABLE, "stream device is unavailable or faulted");
    }

    int32_t error = FGPU_OK;
    Resource * source = find_resource_locked(*runtime, source_id, source_generation, error);
    if (source == nullptr) {
        return error;
    }
    Resource * destination = find_resource_locked(*runtime, destination_id, destination_generation, error);
    if (destination == nullptr) {
        return error;
    }
    if (source->drop_requested || destination->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "transfer buffer is dropping");
    }
    if (source_id == destination_id) {
        return fail(FGPU_INVALID_ARGUMENT, "source and destination buffers must differ");
    }
    if (!bytes_in_bounds(source_offset, bytes, source->byte_length)) {
        return fail(FGPU_INVALID_ARGUMENT, "source range is out of bounds");
    }
    if (!bytes_in_bounds(destination_offset, bytes, destination->byte_length)) {
        return fail(FGPU_INVALID_ARGUMENT, "destination range is out of bounds");
    }
    if (destination->access != FGPU_ACCESS_READ_WRITE) {
        return fail(FGPU_INVALID_ARGUMENT, "destination buffer is not writable");
    }
    Resource * source_owner = underlying_of_locked(*runtime, *source);
    Resource * destination_owner = underlying_of_locked(*runtime, *destination);
    if (source_owner == nullptr || destination_owner == nullptr) {
        return fail(FGPU_INVALID_STATE, "transfer buffer underlying allocation is unavailable");
    }
    if (source_owner->id == destination_owner->id) {
        return fail(FGPU_INVALID_ARGUMENT,
                "source and destination share an underlying allocation");
    }
    const bool source_job_reserved = resource_job_reserved_locked(*runtime, *source);
    const bool destination_job_reserved = resource_job_reserved_locked(*runtime, *destination);
    if (allow_reserved_endpoints) {
        if (source->underlying_id != 0 || destination->underlying_id != 0 ||
            source->job_reservations == 0 || destination->job_reservations == 0) {
            return fail(FGPU_INVALID_STATE,
                    "reserved transfer requires job-retained base source and destination buffers");
        }
    } else if (source_job_reserved || destination_job_reserved) {
        return fail(FGPU_BUSY,
                "transfer endpoint is exclusively reserved by an active provider job");
    }
    Resolved source_resolved{};
    Resolved destination_resolved{};
    if (!resolve_resource(*runtime, *source, source_resolved, error)) {
        return error;
    }
    if (!resolve_resource(*runtime, *destination, destination_resolved, error)) {
        return error;
    }
    bool source_host = is_host_memory_kind(source_resolved.memory_kind);
    bool destination_host = is_host_memory_kind(destination_resolved.memory_kind);
    bool source_device = is_device_memory_kind(source_resolved.memory_kind);
    bool destination_device = is_device_memory_kind(destination_resolved.memory_kind);
    if (source_resolved.memory_kind == FGPU_MEMORY_PEER_DEVICE ||
        destination_resolved.memory_kind == FGPU_MEMORY_PEER_DEVICE) {
        return fail(FGPU_UNSUPPORTED, "peer device transfers are not supported");
    }
    uint32_t direction = 0;
    if (source_host && destination_device) {
        direction = FGPU_DIRECTION_H2D;
    } else if (source_device && destination_host) {
        direction = FGPU_DIRECTION_D2H;
    } else if (source_device && destination_device) {
        direction = FGPU_DIRECTION_D2D;
    } else if (source_host && destination_host) {
        direction = FGPU_DIRECTION_H2H;
    } else {
        return fail(FGPU_UNSUPPORTED, "unsupported buffer placement combination");
    }
    if (direction != FGPU_DIRECTION_H2H) {
        if (stream_dev.backend != FGPU_BACKEND_CUDA) {
            return fail(FGPU_INVALID_ARGUMENT,
                    "device transfers require a stream on the CUDA device");
        }
        uint32_t endpoint_index = direction == FGPU_DIRECTION_H2D
                ? destination->device_index : source->device_index;
        if (endpoint_index != stream_device_index) {
            return fail(FGPU_INVALID_ARGUMENT, "buffer belongs to a different device than the stream");
        }
        if (direction == FGPU_DIRECTION_D2D &&
            (source->device_index != stream_device_index ||
             destination->device_index != stream_device_index)) {
            return fail(FGPU_UNSUPPORTED, "cross-device device-to-device copies are not supported");
        }
        if (direction == FGPU_DIRECTION_H2D || direction == FGPU_DIRECTION_D2H) {
            Resource * host_owner = direction == FGPU_DIRECTION_H2D ? source_owner : destination_owner;
            if (host_owner->memory_kind == FGPU_MEMORY_HOST_PINNED &&
                host_owner->device_index != stream_device_index) {
                return fail(FGPU_UNSUPPORTED,
                        "pinned host buffer belongs to a different device than the stream");
            }
        }
    }
    bool asynchronous = false;
    bool pinned_host = false;
    if (direction == FGPU_DIRECTION_H2D || direction == FGPU_DIRECTION_D2H) {
        Resource * host_owner = direction == FGPU_DIRECTION_H2D ? source_owner : destination_owner;
        if (host_owner->memory_kind == FGPU_MEMORY_HOST_PINNED) {
            asynchronous = true;
            pinned_host = true;
        }
    } else if (direction == FGPU_DIRECTION_D2D) {
        asynchronous = true;
    }

    if (!asynchronous && stream_dev.backend == FGPU_BACKEND_CUDA) {
        int32_t status = synchronize_stream_locked(*runtime, stream_id, nullptr, nullptr);
        if (status != FGPU_OK) {
            return status;
        }
        stream_it = runtime->streams.find(stream_id);
        if (stream_it == runtime->streams.end()) {
            return fail(FGPU_INTERNAL, "stream disappeared during transfer submission");
        }
        source = find_resource_locked(*runtime, source_id, source_generation, error);
        if (source == nullptr) {
            return error;
        }
        destination = find_resource_locked(*runtime, destination_id, destination_generation, error);
        if (destination == nullptr) {
            return error;
        }
        if (source->drop_requested || destination->drop_requested) {
            return fail(FGPU_ALREADY_RELEASED, "transfer buffer is dropping");
        }
        source_owner = underlying_of_locked(*runtime, *source);
        destination_owner = underlying_of_locked(*runtime, *destination);
        if (source_owner == nullptr || destination_owner == nullptr) {
            return fail(FGPU_INVALID_STATE, "transfer buffer underlying allocation is unavailable");
        }
        if (!resolve_resource(*runtime, *source, source_resolved, error) ||
            !resolve_resource(*runtime, *destination, destination_resolved, error)) {
            return error;
        }
    }

    auto ordering_stream_it = runtime->streams.find(stream_id);
    if (ordering_stream_it == runtime->streams.end()) {
        return fail(FGPU_NOT_FOUND, "stream id is not live");
    }
    const std::map<uint64_t, uint64_t> & stream_dependencies =
            ordering_stream_it->second.dependencies;
    if (!can_acquire_operation(*runtime, *source, OP_ACCESS_READ, stream_id,
                stream_dependencies) ||
        !can_acquire_operation(*runtime, *destination, OP_ACCESS_WRITE, stream_id,
                stream_dependencies)) {
        return fail(FGPU_BUSY, "source or destination buffer has conflicting active access");
    }
    uint64_t stream_seq = ++ordering_stream_it->second.local_seq;

    Operation op;
    op.id = runtime->next_id++;
    op.stream_seq = stream_seq;
    op.device_index = stream_device_index;
    op.direction = direction;
    op.asynchronous = asynchronous;
    op.pinned_host = pinned_host;
    op.source_resource_id = source_id;
    op.source_generation = source->generation;
    op.dest_resource_id = destination_id;
    op.dest_generation = destination->generation;
    op.source_underlying_id = source->underlying_id;
    op.dest_underlying_id = destination->underlying_id;
    op.byte_length = bytes;
    op.stream_id = stream_id;
    uint64_t submission_start = now_ns();
    op.submit_ns = submission_start;

    OpAccess source_access{op.id, stream_id, stream_seq, OP_ACCESS_READ};
    OpAccess destination_access{op.id, stream_id, stream_seq, OP_ACCESS_WRITE};
    inc_readers(*runtime, *source);
    add_operation_access(*runtime, *source, source_access);
    inc_writers(*runtime, *destination);
    add_operation_access(*runtime, *destination, destination_access);
    inc_pending(*runtime, *source);
    inc_pending(*runtime, *destination);

    count_transfer_request(*runtime, direction, bytes, asynchronous);

    void * source_host_ptr = source_resolved.host_ptr == nullptr
            ? nullptr : static_cast<char *>(source_resolved.host_ptr) + source_offset;
    void * destination_host_ptr = destination_resolved.host_ptr == nullptr
            ? nullptr : static_cast<char *>(destination_resolved.host_ptr) + destination_offset;
    CUdeviceptr source_device_ptr = source_resolved.device_ptr == 0
            ? 0 : source_resolved.device_ptr + source_offset;
    CUdeviceptr destination_device_ptr = destination_resolved.device_ptr == 0
            ? 0 : destination_resolved.device_ptr + destination_offset;

    if (!asynchronous) {
        uint64_t copy_start = now_ns();
        int32_t status = FGPU_OK;
        if (direction == FGPU_DIRECTION_H2H) {
            std::memmove(destination_host_ptr, source_host_ptr, static_cast<size_t>(bytes));
        } else if (direction == FGPU_DIRECTION_H2D) {
            ContextGuard guard(*runtime, stream_device_index);
            if (!guard.ok) {
                status = fail(FGPU_DEVICE_UNAVAILABLE, "transfer device context is not available");
            } else {
                CUresult rc = cuda_api().memcpy_htod(destination_device_ptr, source_host_ptr,
                        static_cast<size_t>(bytes));
                if (rc != CUDA_SUCCESS) {
                    status = cuda_fail(rc, "cuMemcpyHtoD");
                }
            }
        } else if (direction == FGPU_DIRECTION_D2H) {
            ContextGuard guard(*runtime, stream_device_index);
            if (!guard.ok) {
                status = fail(FGPU_DEVICE_UNAVAILABLE, "transfer device context is not available");
            } else {
                CUresult rc = cuda_api().memcpy_dtoh(destination_host_ptr, source_device_ptr,
                        static_cast<size_t>(bytes));
                if (rc != CUDA_SUCCESS) {
                    status = cuda_fail(rc, "cuMemcpyDtoH");
                }
            }
        } else {
            status = fail(FGPU_UNSUPPORTED, "unsupported synchronous transfer direction");
        }
        uint64_t copy_end = now_ns();
        if (status != FGPU_OK) {
            if (status == FGPU_CUDA_ERROR || status == FGPU_DEVICE_UNAVAILABLE ||
                status == FGPU_DEVICE_NOT_INITIALIZED) {
                std::string message = g_last_error;
                record_runtime_quarantine_locked(*runtime, stream_device_index,
                        status == FGPU_DEVICE_UNAVAILABLE || status == FGPU_DEVICE_NOT_INITIALIZED
                                ? FGPU_FAILURE_CONTEXT_UNAVAILABLE : FGPU_FAILURE_CUDA_DRIVER,
                        FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                        g_last_cuda_result != 0 ? g_last_cuda_result : status,
                        message);
                op.state = 2;
                op.failure_code = g_last_cuda_result != 0 ? g_last_cuda_result : status;
                op.failure_message = bounded_safety_message(message);
                op.failure_cause = status == FGPU_DEVICE_UNAVAILABLE || status == FGPU_DEVICE_NOT_INITIALIZED
                        ? FGPU_FAILURE_CONTEXT_UNAVAILABLE : FGPU_FAILURE_CUDA_DRIVER;
                op.failure_source = FGPU_FAILURE_SOURCE_STAGING_RUNTIME;
                op.failure_observed_ns = wall_time_ns();
                op.quarantined = true;
                op.fault_epoch = runtime->fault_epoch;
                uint64_t operation_id = op.id;
                runtime->operations[operation_id] = op;
                runtime->safety_counters.operations_retained++;
                runtime->devices[stream_device_index].safety_counters.operations_retained++;
                runtime->stats.transfer_failed++;
                runtime->failed_transfer_bytes += bytes;
                return status;
            }
            release_operation_leases_locked(*runtime, op);
            runtime->stats.transfer_failed++;
            runtime->failed_transfer_bytes += bytes;
            cleanup_deferred_locked(*runtime);
            return status;
        }
        op.state = 1;
        op.duration_ns = copy_end - copy_start;
        op.wait_ns = 0;
        release_operation_leases_locked(*runtime, op);
        runtime->stats.transfer_completed++;
        runtime->completed_transfer_bytes += bytes;
        uint64_t operation_id = op.id;
        runtime->operations[operation_id] = op;
        cleanup_deferred_locked(*runtime);
        if (out_completed != nullptr) {
            *out_completed = 1;
        }
        fill_transfer_report(op, out_report);
        *out_operation = operation_id;
        return FGPU_OK;
    }

    CudaApi & api = cuda_api();
    ContextGuard guard(*runtime, stream_device_index);
    if (!guard.ok) {
        std::string message = "async transfer device context is not available";
        record_runtime_quarantine_locked(*runtime, stream_device_index,
                FGPU_FAILURE_CONTEXT_UNAVAILABLE, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
                FGPU_DEVICE_UNAVAILABLE, message);
        op.state = 2;
        op.failure_code = FGPU_DEVICE_UNAVAILABLE;
        op.failure_message = message;
        op.failure_cause = FGPU_FAILURE_CONTEXT_UNAVAILABLE;
        op.failure_source = FGPU_FAILURE_SOURCE_STAGING_RUNTIME;
        op.failure_observed_ns = wall_time_ns();
        op.quarantined = true;
        op.fault_epoch = runtime->fault_epoch;
        uint64_t operation_id = op.id;
        runtime->operations[operation_id] = op;
        runtime->safety_counters.operations_retained++;
        runtime->devices[stream_device_index].safety_counters.operations_retained++;
        runtime->stats.transfer_failed++;
        runtime->failed_transfer_bytes += bytes;
        return fail(FGPU_DEVICE_UNAVAILABLE, message);
    }
    auto stream_native_it = runtime->streams.find(stream_id);
    if (stream_native_it == runtime->streams.end()) {
        release_operation_leases_locked(*runtime, op);
        runtime->stats.transfer_failed++;
        runtime->failed_transfer_bytes += bytes;
        cleanup_deferred_locked(*runtime);
        return fail(FGPU_INTERNAL, "stream disappeared during async submission");
    }
    CUstream native_stream = stream_native_it->second.native;
    CUevent start_event = nullptr;
    CUevent end_event = nullptr;
    CUresult rc = api.event_create(&start_event, 0);
    if (rc == CUDA_SUCCESS) {
        rc = api.event_create(&end_event, 0);
    }
    if (rc == CUDA_SUCCESS) {
        rc = api.event_record(start_event, native_stream);
    }
    if (rc == CUDA_SUCCESS) {
        if (direction == FGPU_DIRECTION_H2D) {
            rc = api.memcpy_htod_async(destination_device_ptr, source_host_ptr,
                    static_cast<size_t>(bytes), native_stream);
        } else if (direction == FGPU_DIRECTION_D2H) {
            rc = api.memcpy_dtoh_async(destination_host_ptr, source_device_ptr,
                    static_cast<size_t>(bytes), native_stream);
        } else if (direction == FGPU_DIRECTION_D2D) {
            rc = api.memcpy_dtod_async(destination_device_ptr, source_device_ptr,
                    static_cast<size_t>(bytes), native_stream);
        } else {
            rc = 1;
        }
    }
    if (rc == CUDA_SUCCESS) {
        rc = api.event_record(end_event, native_stream);
    }
    if (rc != CUDA_SUCCESS) {
        std::string message = "async transfer submission failed: " + cuda_error_text(rc);
        record_runtime_quarantine_locked(*runtime, stream_device_index,
                FGPU_FAILURE_CUDA_DRIVER, FGPU_FAILURE_CUDA_DRIVER,
                static_cast<int32_t>(rc), message);
        op.state = 2;
        op.failure_code = static_cast<int32_t>(rc);
        op.failure_message = bounded_safety_message(message);
        op.failure_cause = FGPU_FAILURE_CUDA_DRIVER;
        op.failure_source = FGPU_FAILURE_CUDA_DRIVER;
        op.failure_observed_ns = wall_time_ns();
        op.quarantined = true;
        op.fault_epoch = runtime->fault_epoch;
        op.start_event = start_event;
        op.end_event = end_event;
        uint64_t operation_id = op.id;
        runtime->operations[operation_id] = op;
        runtime->safety_counters.operations_retained++;
        runtime->devices[stream_device_index].safety_counters.operations_retained++;
        runtime->stats.transfer_failed++;
        runtime->failed_transfer_bytes += bytes;
        return cuda_fail(rc, "async transfer submission");
    }
    op.state = 0;
    op.start_event = start_event;
    op.end_event = end_event;
    op.pinned_host = pinned_host;
    uint64_t operation_id = op.id;
    runtime->operations[operation_id] = op;
    auto pending_stream_it = runtime->streams.find(stream_id);
    if (pending_stream_it != runtime->streams.end()) {
        pending_stream_it->second.pending_operations++;
    }
    runtime->stats.inflight_operations++;
    if (out_completed != nullptr) {
        *out_completed = 0;
    }
    fill_transfer_report(op, out_report);
    *out_operation = operation_id;
    return FGPU_OK;
}

} // namespace

extern "C" {

int32_t fgpu_transfer_submit(uint64_t runtime_handle,
        uint64_t source_id, uint64_t source_generation, uint64_t source_offset,
        uint64_t destination_id, uint64_t destination_generation, uint64_t destination_offset,
        uint64_t bytes, uint64_t stream_id,
        uint64_t * out_operation, uint32_t * out_completed, fgpu_transfer_report * out_report) {
    return submit_transfer_impl(runtime_handle, source_id, source_generation, source_offset,
            destination_id, destination_generation, destination_offset, bytes, stream_id,
            out_operation, out_completed, out_report, false);
}

int32_t fgpu_transfer_submit_reserved(uint64_t runtime_handle,
        uint64_t source_id, uint64_t source_generation, uint64_t source_offset,
        uint64_t destination_id, uint64_t destination_generation, uint64_t destination_offset,
        uint64_t bytes, uint64_t stream_id,
        uint64_t * out_operation, uint32_t * out_completed, fgpu_transfer_report * out_report) {
    return submit_transfer_impl(runtime_handle, source_id, source_generation, source_offset,
            destination_id, destination_generation, destination_offset, bytes, stream_id,
            out_operation, out_completed, out_report, true);
}

int32_t fgpu_transfer_query(uint64_t runtime_handle, uint64_t operation_id,
        fgpu_transfer_report * out_report) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->operations.find(operation_id);
    if (it == runtime->operations.end()) {
        return fail(FGPU_NOT_FOUND, "operation id is not live");
    }
    return query_operation_locked(*runtime, it->second, out_report, false, nullptr);
}

int32_t fgpu_transfer_wait(uint64_t runtime_handle, uint64_t operation_id,
        fgpu_transfer_report * out_report) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->operations.find(operation_id);
    if (it == runtime->operations.end()) {
        return fail(FGPU_NOT_FOUND, "operation id is not live");
    }
    uint64_t waited_ns = 0;
    int32_t status = query_operation_locked(*runtime, it->second, out_report, true, &waited_ns);
    if (status == FGPU_OK) {
        fill_transfer_report(it->second, out_report);
    }
    return status;
}

int32_t fgpu_transfer_cancel(uint64_t runtime_handle, uint64_t operation_id,
        fgpu_transfer_report * out_report) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    // Observe completion/failure before classifying cancellation. A copy may
    // already be complete on the device while the caller has not polled it;
    // reporting that operation as non-interruptible would be misleading.
    poll_all_locked(*runtime);
    auto it = runtime->operations.find(operation_id);
    if (it == runtime->operations.end()) {
        return fail(FGPU_NOT_FOUND, "operation id is not live");
    }
    Operation & op = it->second;
    fill_transfer_report(op, out_report);
    if (op.state == 0) {
        return fail(FGPU_CANCELLATION_UNSUPPORTED,
                "in-flight GPU transfer cancellation is not supported");
    }
    if (op.state == 2) {
        g_last_error = op.failure_message;
        g_last_cuda_result = op.failure_cause == FGPU_FAILURE_CUDA_DRIVER
                ? op.failure_code : 0;
        return op.failure_code != 0 ? FGPU_CUDA_ERROR : FGPU_INTERNAL;
    }
    return FGPU_OK;
}

int32_t fgpu_transfer_release(uint64_t runtime_handle, uint64_t operation_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->operations.find(operation_id);
    if (it == runtime->operations.end()) {
        return fail(FGPU_NOT_FOUND, "operation id is not live");
    }
    Operation & op = it->second;
    if (op.handle_released) {
        return FGPU_OK;
    }
    op.handle_released = true;
    prune_released_operations_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_lease_acquire(uint64_t runtime_handle, uint64_t resource_id, uint64_t generation,
        uint32_t mode, uint64_t * out_lease) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    return acquire_lease_on_resource_locked(*runtime, resource_id, generation, mode, 0, 0,
            out_lease);
}

int32_t fgpu_lease_release(uint64_t runtime_handle, uint64_t lease_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->leases.find(lease_id);
    if (it == runtime->leases.end()) {
        return fail(FGPU_NOT_FOUND, "lease id is not live");
    }
    Lease & lease = it->second;
    if (!lease.active) {
        return fail(FGPU_ALREADY_RELEASED, "lease has already been released");
    }
    if (lease.binding_id != 0) {
        auto binding_it = runtime->bindings.find(lease.binding_id);
        if (binding_it != runtime->bindings.end() &&
            binding_it->second.generation == lease.binding_generation &&
            binding_it->second.active_leases > 0) {
            binding_it->second.active_leases--;
        }
    }
    auto resource_it = runtime->resources.find(lease.resource_id);
    if (resource_it != runtime->resources.end() &&
        (lease.resource_generation == 0 ||
         resource_it->second.generation == lease.resource_generation)) {
        if (lease.mode == FGPU_LEASE_SHARED_READ) {
            dec_lease_readers(*runtime, resource_it->second);
        } else {
            dec_lease_writers(*runtime, resource_it->second);
        }
    }
    lease.active = false;
    runtime->stats.lease_releases++;
    if (runtime->stats.active_leases > 0) {
        runtime->stats.active_leases--;
    }
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_binding_create(uint64_t runtime_handle, uint64_t resource_id, uint64_t generation,
        uint32_t kind, uint32_t device_index, uint64_t * out_binding,
        uint64_t * out_binding_generation) {
    if (out_binding == nullptr || out_binding_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "binding output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (kind < FGPU_RESOURCE_DENSE || kind > FGPU_RESOURCE_STAGING) {
        return fail(FGPU_INVALID_ARGUMENT, "invalid binding resource kind");
    }
    int32_t error = FGPU_OK;
    validate_runtime_device(*runtime, device_index, true, false, error);
    if (error != FGPU_OK) {
        return error;
    }
    Resource * resource = find_resource_locked(*runtime, resource_id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    if (resource->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "resource is dropping");
    }
    if (resource_job_reserved_locked(*runtime, *resource)) {
        return fail(FGPU_BUSY, "resource is retained by an active provider job; binding refused");
    }
    if (resource->device_index != device_index) {
        return fail(FGPU_INVALID_ARGUMENT, "binding device does not match resource device");
    }
    Resource * owner = underlying_of_locked(*runtime, *resource);
    if (owner == nullptr) {
        return fail(FGPU_INVALID_STATE, "binding resource underlying allocation is unavailable");
    }
    if (resource->pending_operations > 0 || !resource->accesses.empty() ||
        (owner != resource && (owner->pending_operations > 0 || !owner->accesses.empty()))) {
        return fail(FGPU_BUSY, "resource has active transfer operations; publication refused");
    }
    Binding binding;
    binding.id = runtime->next_id++;
    binding.generation = runtime->next_binding_generation++;
    binding.resource_id = resource->id;
    binding.resource_generation = resource->generation;
    binding.kind = kind;
    binding.device_index = device_index;
    binding.active_leases = 0;
    binding.drop_requested = false;
    resource->binding_count++;
    uint64_t binding_id = binding.id;
    uint64_t binding_generation = binding.generation;
    runtime->bindings[binding_id] = binding;
    runtime->stats.bindings_created++;
    runtime->stats.active_bindings++;
    *out_binding = binding_id;
    *out_binding_generation = binding_generation;
    g_last_error.clear();
    return FGPU_OK;
}

int32_t fgpu_binding_get_info(uint64_t runtime_handle, uint64_t binding_id, uint64_t generation,
        fgpu_binding_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "binding info output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Binding * binding = find_binding_locked(*runtime, binding_id, generation, error);
    if (binding == nullptr) {
        return error;
    }
    uint32_t pending = 0;
    auto resource_it = runtime->resources.find(binding->resource_id);
    if (resource_it != runtime->resources.end() &&
        resource_it->second.generation == binding->resource_generation) {
        pending = resource_it->second.pending_operations;
    }
    std::memset(out, 0, sizeof(*out));
    out->binding_id = binding->id;
    out->binding_generation = binding->generation;
    out->resource_id = binding->resource_id;
    out->resource_generation = binding->resource_generation;
    out->kind = binding->kind;
    out->device_index = binding->device_index;
    out->active_leases = binding->active_leases;
    out->pending_operations = pending;
    out->state = binding->drop_requested ? 2u : 1u;
    out->release_deferred = binding->drop_requested ? 1u : 0u;
    return FGPU_OK;
}

int32_t fgpu_binding_lease_acquire(uint64_t runtime_handle, uint64_t binding_id,
        uint64_t generation, uint32_t mode, uint64_t * out_lease) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Binding * binding = find_binding_locked(*runtime, binding_id, generation, error);
    if (binding == nullptr) {
        return error;
    }
    if (binding->drop_requested) {
        return fail(FGPU_INVALID_STATE, "binding is dropping");
    }
    int32_t status = acquire_lease_on_resource_locked(*runtime, binding->resource_id,
            binding->resource_generation, mode, binding->id, binding->generation, out_lease);
    if (status != FGPU_OK) {
        return status;
    }
    binding = find_binding_locked(*runtime, binding_id, generation, error);
    if (binding != nullptr) {
        binding->active_leases++;
    }
    return FGPU_OK;
}

int32_t fgpu_binding_release(uint64_t runtime_handle, uint64_t binding_id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Binding * binding = find_binding_locked(*runtime, binding_id, generation, error);
    if (binding == nullptr) {
        return error;
    }
    if (binding->drop_requested) {
        return fail(FGPU_ALREADY_RELEASED, "binding release is already pending");
    }
    if (binding->active_leases > 0) {
        return fail(FGPU_BUSY, "binding has active leases");
    }
    auto resource_it = runtime->resources.find(binding->resource_id);
    if (resource_it != runtime->resources.end() &&
        resource_it->second.generation == binding->resource_generation &&
        resource_it->second.binding_count > 0) {
        resource_it->second.binding_count--;
    }
    runtime->bindings.erase(binding_id);
    runtime->stats.bindings_released++;
    if (runtime->stats.active_bindings > 0) {
        runtime->stats.active_bindings--;
    }
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_binding_drop(uint64_t runtime_handle, uint64_t binding_id, uint64_t generation) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Binding * binding = find_binding_locked(*runtime, binding_id, generation, error);
    if (binding == nullptr) {
        return error;
    }
    if (binding->drop_requested) {
        return FGPU_OK;
    }
    binding->drop_requested = true;
    cleanup_deferred_locked(*runtime);
    return FGPU_OK;
}

int32_t fgpu_runtime_binding_count(uint64_t runtime_handle, uint32_t * out_count) {
    if (out_count == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "binding count output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    *out_count = static_cast<uint32_t>(runtime->bindings.size());
    return FGPU_OK;
}

int32_t fgpu_runtime_binding_at(uint64_t runtime_handle, uint32_t index,
        uint64_t * out_binding, uint64_t * out_generation) {
    if (out_binding == nullptr || out_generation == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "binding enumeration output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->bindings.size()) {
        return fail(FGPU_NOT_FOUND, "binding index is out of range");
    }
    auto it = runtime->bindings.begin();
    std::advance(it, index);
    *out_binding = it->second.id;
    *out_generation = it->second.generation;
    return FGPU_OK;
}

uint32_t fgpu_runtime_safety_contract_version(void) {
    return FGPU_SAFETY_CONTRACT_VERSION;
}

int32_t fgpu_last_cuda_result(void) {
    return g_last_cuda_result;
}

int32_t fgpu_runtime_safety_get(uint64_t runtime_handle, fgpu_runtime_safety_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "runtime safety output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    bool quarantined = false;
    uint64_t fault_epoch = runtime->fault_epoch;
    const SafetyFailure * latest_failure = runtime->safety_failure.recorded()
            ? &runtime->safety_failure : nullptr;
    for (const auto & entry : runtime->devices) {
        if (entry.quarantined) {
            quarantined = true;
            if (entry.fault_epoch > fault_epoch) {
                fault_epoch = entry.fault_epoch;
            }
            if (entry.safety_failure.recorded() &&
                (latest_failure == nullptr || entry.safety_failure.fault_epoch > latest_failure->fault_epoch)) {
                latest_failure = &entry.safety_failure;
            }
        }
    }
    std::memset(out, 0, sizeof(*out));
    out->contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    out->health = quarantined ? FGPU_SCOPE_QUARANTINED : FGPU_SCOPE_HEALTHY;
    out->can_accept_work = (quarantined || runtime_has_safety_quarantine_locked(*runtime)) ? 0u : 1u;
    out->can_shutdown = out->can_accept_work;
    out->active_operations = count_active_operations_locked(*runtime);
    out->quarantined_operations = count_quarantined_operations_locked(*runtime);
    out->quarantined_resources = count_quarantined_resources_locked(*runtime);
    out->fault_epoch = fault_epoch;
    out->failures_observed = runtime->safety_counters.failures_observed;
    out->operations_retained = runtime->safety_counters.operations_retained;
    out->resources_quarantined = runtime->safety_counters.resources_quarantined;
    if (latest_failure != nullptr) {
        copy_failure_info(*latest_failure, &out->failure);
    } else {
        out->failure.contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    }
    return FGPU_OK;
}

int32_t fgpu_device_safety_get(uint64_t runtime_handle, uint32_t index,
        fgpu_device_safety_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "device safety output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    const Device & dev = runtime->devices[index];
    std::memset(out, 0, sizeof(*out));
    out->contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    out->device_index = index;
    out->health = dev.quarantined ? FGPU_SCOPE_QUARANTINED : FGPU_SCOPE_HEALTHY;
    out->can_accept_work = device_can_accept_work(dev) && !dev.quarantined ? 1u : 0u;
    out->can_shutdown = out->can_accept_work;
    uint32_t active_ops = 0;
    uint32_t quarantined_ops = 0;
    uint32_t quarantined_resources = 0;
    for (const auto & entry : runtime->operations) {
        if (entry.second.device_index != index) {
            continue;
        }
        if (entry.second.state == 0) {
            ++active_ops;
        }
        if (entry.second.quarantined) {
            ++quarantined_ops;
        }
    }
    for (const auto & entry : runtime->resources) {
        if (entry.second.device_index == index && entry.second.quarantined) {
            ++quarantined_resources;
        }
    }
    out->active_operations = active_ops;
    out->quarantined_operations = quarantined_ops;
    out->quarantined_resources = quarantined_resources;
    out->fault_epoch = dev.fault_epoch;
    out->failures_observed = dev.safety_counters.failures_observed;
    out->operations_retained = dev.safety_counters.operations_retained;
    out->resources_quarantined = dev.safety_counters.resources_quarantined;
    if (dev.safety_failure.recorded()) {
        copy_failure_info(dev.safety_failure, &out->failure);
    } else {
        out->failure.contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    }
    return FGPU_OK;
}

int32_t fgpu_resource_safety_get(uint64_t runtime_handle, uint64_t id, uint64_t generation,
        fgpu_resource_safety_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "resource safety output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    int32_t error = FGPU_OK;
    Resource * resource = find_resource_locked(*runtime, id, generation, error);
    if (resource == nullptr) {
        return error;
    }
    const Device & dev = runtime->devices[resource->device_index];
    bool quarantined = resource->quarantined || dev.quarantined;
    std::memset(out, 0, sizeof(*out));
    out->contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    out->quarantined = quarantined ? 1u : 0u;
    out->device_index = resource->device_index;
    out->resource_id = resource->id;
    out->generation = resource->generation;
    out->fault_epoch = resource->quarantine_epoch != 0
            ? resource->quarantine_epoch : dev.fault_epoch;
    if (resource->quarantined || dev.quarantined) {
        copy_failure_info(dev.safety_failure.recorded() ? dev.safety_failure : runtime->safety_failure,
                &out->failure);
    } else {
        out->failure.contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    }
    return FGPU_OK;
}

int32_t fgpu_operation_safety_get(uint64_t runtime_handle, uint64_t operation_id,
        fgpu_operation_safety_info * out) {
    if (out == nullptr) {
        return fail(FGPU_INVALID_ARGUMENT, "operation safety output pointer is null");
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    auto it = runtime->operations.find(operation_id);
    if (it == runtime->operations.end()) {
        return fail(FGPU_NOT_FOUND, "operation id is not live");
    }
    const Operation & op = it->second;
    std::memset(out, 0, sizeof(*out));
    out->contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    out->state = op.state == 0 ? 0u : (op.state == 1 ? 1u : 2u);
    out->device_index = op.device_index;
    out->operation_id = op.id;
    out->stream_id = op.stream_id;
    out->fault_epoch = op.fault_epoch;
    if (op.state == 2 || op.quarantined) {
        SafetyFailure failure;
        failure.cause = op.failure_cause != 0 ? op.failure_cause : FGPU_FAILURE_CUDA_DRIVER;
        failure.source = op.failure_source;
        failure.status = op.failure_code;
        failure.fault_epoch = op.fault_epoch;
        failure.observed_ns = op.failure_observed_ns != 0
                ? op.failure_observed_ns : wall_time_ns();
        failure.message = op.failure_message;
        copy_failure_info(failure, &out->failure);
    } else {
        out->failure.contract_version = FGPU_SAFETY_CONTRACT_VERSION;
    }
    return FGPU_OK;
}

int32_t fgpu_test_force_device_quarantine(uint64_t runtime_handle, uint32_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Runtime * runtime = find_runtime_locked(runtime_handle);
    if (runtime == nullptr) {
        return fail(FGPU_NOT_FOUND, "runtime handle is not live");
    }
    if (index >= runtime->devices.size()) {
        return fail(FGPU_INVALID_ARGUMENT, "device index is out of range");
    }
    record_runtime_quarantine_locked(*runtime, index,
            FGPU_FAILURE_UNKNOWN, FGPU_FAILURE_SOURCE_STAGING_RUNTIME,
            FGPU_INTERNAL, "test-only forced device quarantine");
    return FGPU_OK;
}

int32_t fgpu_last_error(char * out, uint64_t size) {
    if (out == nullptr || size == 0) {
        return fail(FGPU_INVALID_ARGUMENT, "last error output pointer or size is invalid");
    }
    copy_string(out, static_cast<size_t>(size), g_last_error);
    return FGPU_OK;
}

} // extern "C"
