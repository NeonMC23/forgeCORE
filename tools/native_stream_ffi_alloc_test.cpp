// Deterministic allocation-failure regression test for the native streaming
// FFI exception guard (FC-N14).
//
// This executable links against the patched pinned native libraries using only
// the public C API. Its global C++ allocation overrides fail the first
// allocation with std::bad_alloc; calling stream FFI wrappers whose lambdas
// previously required a heap-allocated std::function must return a status
// without throwing across the C ABI or allocating before the guard.
//
// Build/run through scripts/test-native-stream-ffi-alloc-failure.sh.

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace {

thread_local long long g_fail_at = -1;
thread_local long long g_alloc_seen = 0;

void arm_fail_at(long long index) {
    g_fail_at = index;
    g_alloc_seen = 0;
}

void disarm_fail() {
    g_fail_at = -1;
    g_alloc_seen = 0;
}

[[noreturn]] void allocation_failed() {
    throw std::bad_alloc();
}

void * allocate_checked(std::size_t size) {
    if (g_fail_at >= 0 && g_alloc_seen++ == g_fail_at) {
        allocation_failed();
    }
    void * ptr = std::malloc(size == 0 ? 1 : size);
    if (ptr == nullptr) {
        allocation_failed();
    }
    return ptr;
}

void * allocate_aligned_checked(std::size_t size, std::align_val_t alignment) {
    if (g_fail_at >= 0 && g_alloc_seen++ == g_fail_at) {
        allocation_failed();
    }
    const std::size_t align = static_cast<std::size_t>(alignment);
    std::size_t rounded = size == 0 ? align : size;
    if (rounded % align != 0) {
        const std::size_t rem = rounded % align;
        rounded += align - rem;
    }
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, rounded) != 0 || ptr == nullptr) {
        allocation_failed();
    }
    return ptr;
}

struct TestFailure : std::runtime_error {
    explicit TestFailure(const std::string & message) : std::runtime_error(message) {}
};

bool check(bool condition, const std::string & message) {
    if (!condition) {
        throw TestFailure(message);
    }
    return true;
}

struct QuietLog {
    static void log(ggml_log_level, const char *, void *) {}
};

struct Fixture {
    llama_model * model = nullptr;

    explicit Fixture(const char * model_path) {
        llama_log_set(&QuietLog::log, nullptr);
        llama_backend_init();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        model = llama_model_load_from_file(model_path, mp);
        check(model != nullptr, "failed to load fixture model");
    }

    ~Fixture() {
        if (model != nullptr) {
            llama_model_free(model);
        }
    }

    llama_context * open_context() const {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = 16;
        cp.n_ubatch = 16;
        cp.n_seq_max = 1;
        cp.n_threads = 1;
        cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = false;
        cp.op_offload = false;
        llama_context * ctx = llama_init_from_model(model, cp);
        check(ctx != nullptr, "failed to open native context");
        return ctx;
    }
};

struct CallResult {
    int32_t status = 0;
    bool escaped = false;
    long long allocations = 0;
};

template <typename Fn>
CallResult call_with_first_allocation_failure(Fn && fn) {
    CallResult result;
    arm_fail_at(0);
    try {
        result.status = fn();
    } catch (...) {
        result.escaped = true;
    }
    result.allocations = g_alloc_seen;
    disarm_fail();
    return result;
}

} // namespace

void * operator new(std::size_t size) {
    return allocate_checked(size);
}

void * operator new[](std::size_t size) {
    return allocate_checked(size);
}

void * operator new(std::size_t size, const std::nothrow_t &) noexcept {
    try {
        return allocate_checked(size);
    } catch (...) {
        return nullptr;
    }
}

void * operator new[](std::size_t size, const std::nothrow_t &) noexcept {
    try {
        return allocate_checked(size);
    } catch (...) {
        return nullptr;
    }
}

void * operator new(std::size_t size, std::align_val_t alignment) {
    return allocate_aligned_checked(size, alignment);
}

void * operator new[](std::size_t size, std::align_val_t alignment) {
    return allocate_aligned_checked(size, alignment);
}

void * operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t &) noexcept {
    try {
        return allocate_aligned_checked(size, alignment);
    } catch (...) {
        return nullptr;
    }
}

void * operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t &) noexcept {
    try {
        return allocate_aligned_checked(size, alignment);
    } catch (...) {
        return nullptr;
    }
}

void operator delete(void * ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void * ptr) noexcept {
    std::free(ptr);
}

void operator delete(void * ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete[](void * ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete(void * ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void * ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete(void * ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void * ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <tiny-llama.gguf>\n", argv[0]);
        return 2;
    }
    try {
        Fixture fixture(argv[1]);
        llama_context * ctx = fixture.open_context();

        // This wrapper's four-reference lambda no longer constructs a
        // std::function before entering the templated guard.
        llama_stream_resource_info info{};
        auto info_result = call_with_first_allocation_failure([&]() {
            return llama_context_streaming_resource_info(
                    ctx, LLAMA_STREAM_RESOURCE_EXPERT, 0, &info);
        });
        check(!info_result.escaped,
                "streaming_resource_info allocation failure escaped the C ABI");
        check(info_result.allocations == 0,
                "streaming_resource_info allocated before/inside the guard");
        check(info_result.status == LLAMA_STREAM_NOT_FOUND,
                "streaming_resource_info unexpected status " +
                        std::to_string(info_result.status));

        // Another guarded wrapper: the inner mutation callback allocates
        // while inside the guard. The guard must translate that allocation
        // failure into LLAMA_STREAM_ALLOCATION_FAILED rather than throwing.
        llama_stream_resource_ref ref{};
        ref.resource_id = 1;
        ref.generation = 1;
        ref.kind = LLAMA_STREAM_RESOURCE_EXPERT;
        llama_stream_bind_result bind{};
        auto unregister_result = call_with_first_allocation_failure([&]() {
            return llama_context_stream_unregister_resource(ctx, &ref, 0, &bind);
        });
        check(!unregister_result.escaped,
                "stream_unregister_resource allocation failure escaped the C ABI");
        check(unregister_result.allocations > 0,
                "stream_unregister_resource did not exercise its inner allocation");
        check(unregister_result.status == LLAMA_STREAM_ALLOCATION_FAILED,
                "stream_unregister_resource unexpected status " +
                        std::to_string(unregister_result.status));

        llama_free(ctx);
        std::printf("native_stream_ffi_alloc_test: PASS\n");
        return 0;
    } catch (const std::exception & error) {
        disarm_fail();
        std::fprintf(stderr, "native_stream_ffi_alloc_test: FAIL: %s\n", error.what());
        return 1;
    } catch (...) {
        disarm_fail();
        std::fprintf(stderr, "native_stream_ffi_alloc_test: FAIL: unknown exception\n");
        return 1;
    }
}
