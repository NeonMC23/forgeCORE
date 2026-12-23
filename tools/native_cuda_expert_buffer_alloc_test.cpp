// Deterministic allocation-failure regression test for the CUDA external
// expert pointer-table FFI proc (FC-N15).
//
// ggml_backend_cuda_buffer_from_expert_ptrs is called directly from Rust
// across the C ABI. Its buffer-type/context/vector/wrapper allocations must
// not let a C++ exception escape and must clean up a partially constructed
// context. The executable overrides global operator new to fail each
// allocation point in turn and checks that the proc returns nullptr with no
// escaped exception and no leaked allocation.
//
// Build/run through scripts/test-native-cuda-expert-buffer-alloc-failure.sh.

#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

namespace {

thread_local long long g_fail_at = -1;
thread_local long long g_alloc_seen = 0;
long long g_live_allocations = 0;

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
    ++g_live_allocations;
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
    ++g_live_allocations;
    return ptr;
}

void free_checked(void * ptr) noexcept {
    if (ptr != nullptr) {
        --g_live_allocations;
        std::free(ptr);
    }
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
    free_checked(ptr);
}

void operator delete[](void * ptr) noexcept {
    free_checked(ptr);
}

void operator delete(void * ptr, std::size_t) noexcept {
    free_checked(ptr);
}

void operator delete[](void * ptr, std::size_t) noexcept {
    free_checked(ptr);
}

void operator delete(void * ptr, std::align_val_t) noexcept {
    free_checked(ptr);
}

void operator delete[](void * ptr, std::align_val_t) noexcept {
    free_checked(ptr);
}

void operator delete(void * ptr, std::size_t, std::align_val_t) noexcept {
    free_checked(ptr);
}

void operator delete[](void * ptr, std::size_t, std::align_val_t) noexcept {
    free_checked(ptr);
}

int main() {
    try {
        const int devices = ggml_backend_cuda_get_device_count();
        check(devices > 0, "no CUDA device available for the expert buffer proc test");

        // The proc validates alignment and never dereferences the device
        // pointer; use a non-null 128-byte-aligned sentinel.
        void * ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(0x10000));
        void * ptrs[1] = { ptr };

        // Warm up one-time CUDA buffer-type initialization, then verify the
        // wrapper returns the exact pointer table.
        ggml_backend_buffer_t warmup =
                ggml_backend_cuda_buffer_from_expert_ptrs(0, ptrs, 1, 4096);
        check(warmup != nullptr, "warmup expert buffer wrap returned null");
        check(ggml_backend_cuda_buffer_get_expert_ptr(warmup, 0) == ptr,
                "warmup expert buffer did not retain the exact pointer");
        ggml_backend_buffer_free(warmup);
        const long long baseline_live = g_live_allocations;

        int failing_points = 0;
        bool reached_success = false;
        for (int point = 0; point < 16; ++point) {
            arm_fail_at(point);
            ggml_backend_buffer_t buffer = nullptr;
            bool escaped = false;
            try {
                buffer = ggml_backend_cuda_buffer_from_expert_ptrs(0, ptrs, 1, 4096);
            } catch (...) {
                escaped = true;
            }
            const long long allocations = g_alloc_seen;
            disarm_fail();
            check(!escaped,
                    "allocation failure at point " + std::to_string(point) +
                            " escaped the CUDA expert buffer C ABI");
            if (buffer != nullptr) {
                check(allocations <= point,
                        "expert buffer wrap allocated and failed without exercising point " +
                                std::to_string(point));
                check(ggml_backend_cuda_buffer_get_expert_ptr(buffer, 0) == ptr,
                        "recovered expert buffer lost its pointer at point " +
                                std::to_string(point));
                ggml_backend_buffer_free(buffer);
                const bool no_leak = g_live_allocations == baseline_live;
                check(no_leak,
                        "successful expert buffer wrap/free leaked at point " +
                                std::to_string(point));
                reached_success = true;
                break;
            }
            check(allocations > point,
                    "expert buffer wrap returned null without an allocation failure at point " +
                            std::to_string(point));
            const bool no_leak = g_live_allocations == baseline_live;
            check(no_leak,
                    "failed expert buffer wrap leaked a C++ allocation at point " +
                            std::to_string(point) + " (allocations=" +
                            std::to_string(allocations) + ", live=" +
                            std::to_string(g_live_allocations) + ", baseline=" +
                            std::to_string(baseline_live) + ")");
            ++failing_points;
        }
        check(failing_points >= 2,
                "expected multiple allocation failure points in the CUDA expert buffer wrap");
        check(reached_success,
                "allocation-failure sweep never reached a successful expert buffer wrap");

        std::printf("native_cuda_expert_buffer_alloc_test: PASS (failing_points=%d)\n",
                failing_points);
        return 0;
    } catch (const std::exception & error) {
        disarm_fail();
        std::fprintf(stderr, "native_cuda_expert_buffer_alloc_test: FAIL: %s\n", error.what());
        return 1;
    } catch (...) {
        disarm_fail();
        std::fprintf(stderr, "native_cuda_expert_buffer_alloc_test: FAIL: unknown exception\n");
        return 1;
    }
}
