// Deterministic allocation-failure regression test for the native paged-KV
// block registry (FC-N23-07-A1/A2).
//
// This executable links against the patched pinned native libraries using only
// the public C API, and overrides the global C++ allocation operators to make
// the Nth allocation inside one paged-KV operation throw std::bad_alloc. It is
// validation tooling, not part of the runtime library.
//
// Build/run through scripts/test-native-paged-kv-alloc-failure.sh.

#include "llama.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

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

struct BlockBuffer {
    uint64_t id = 0;
    void * k = nullptr;
    void * v = nullptr;
    std::size_t bytes = 0;

    BlockBuffer() = default;
    BlockBuffer(const BlockBuffer &) = delete;
    BlockBuffer & operator=(const BlockBuffer &) = delete;
    BlockBuffer(BlockBuffer && other) noexcept
        : id(other.id), k(other.k), v(other.v), bytes(other.bytes) {
        other.k = nullptr;
        other.v = nullptr;
    }
    BlockBuffer & operator=(BlockBuffer && other) noexcept {
        if (this != &other) {
            std::free(k);
            std::free(v);
            id = other.id;
            k = other.k;
            v = other.v;
            bytes = other.bytes;
            other.k = nullptr;
            other.v = nullptr;
        }
        return *this;
    }
    ~BlockBuffer() {
        std::free(k);
        std::free(v);
    }
};

struct Fixture {
    llama_model * model = nullptr;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t n_embd = 0;
    uint32_t block_tokens = 2;
    std::size_t block_bytes = 0;

    explicit Fixture(const char * model_path) {
        llama_log_set(&QuietLog::log, nullptr);
        llama_backend_init();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        model = llama_model_load_from_file(model_path, mp);
        check(model != nullptr, "failed to load fixture model");

        n_layer = llama_model_n_layer(model);
        n_head = llama_model_n_head(model);
        n_head_kv = llama_model_n_head_kv(model);
        n_embd = llama_model_n_embd(model);
        check(n_layer > 0 && n_head > 0 && n_head_kv > 0 && n_embd > 0,
                "fixture model has invalid geometry");
        check(n_embd % n_head == 0, "fixture embedding width is not divisible by head count");
        const int32_t head_dim = n_embd / n_head;
        block_bytes = static_cast<std::size_t>(n_layer) * block_tokens *
                static_cast<std::size_t>(n_head_kv) * static_cast<std::size_t>(head_dim) *
                sizeof(float);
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
        cp.paged_kv = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        check(ctx != nullptr, "failed to open native paged-KV context");
        const int32_t status = llama_context_paged_kv_configure(ctx, block_tokens);
        if (status != LLAMA_PAGED_KV_OK) {
            llama_free(ctx);
            check(false, "paged-KV configure failed with status " + std::to_string(status));
        }
        return ctx;
    }

    BlockBuffer make_block(uint64_t id) const {
        BlockBuffer out;
        out.id = id;
        out.bytes = block_bytes;
        if (posix_memalign(&out.k, 64, block_bytes) != 0 || out.k == nullptr) {
            throw TestFailure("failed to allocate aligned K block buffer");
        }
        if (posix_memalign(&out.v, 64, block_bytes) != 0 || out.v == nullptr) {
            std::free(out.k);
            out.k = nullptr;
            throw TestFailure("failed to allocate aligned V block buffer");
        }
        std::memset(out.k, 0, block_bytes);
        std::memset(out.v, 0, block_bytes);
        return out;
    }

    llama_paged_kv_block descriptor(BlockBuffer & block, uint64_t generation = 1) const {
        llama_paged_kv_block desc{};
        desc.id = block.id;
        desc.generation = generation;
        desc.k = block.k;
        desc.v = block.v;
        desc.k_bytes = block.bytes;
        desc.v_bytes = block.bytes;
        desc.immutable = 0;
        desc.reserved = 0;
        return desc;
    }
};

struct CallResult {
    int32_t status = 0;
    bool escaped = false;
};

template <typename Fn>
CallResult call_with_allocation_failure(long long fail_at, Fn && fn) {
    CallResult result;
    arm_fail_at(fail_at);
    try {
        result.status = fn();
    } catch (const std::bad_alloc &) {
        result.escaped = true;
    } catch (...) {
        result.escaped = true;
    }
    disarm_fail();
    return result;
}

std::map<uint64_t, uint32_t> paged_ref_counts(llama_context * ctx) {
    std::map<uint64_t, uint32_t> counts;
    const int32_t n = llama_context_streaming_resource_count(ctx, LLAMA_STREAM_RESOURCE_PAGED_KV);
    check(n >= 0, "streaming resource count failed: " + std::to_string(n));
    for (int32_t index = 0; index < n; ++index) {
        llama_stream_resource_info info{};
        const int32_t status = llama_context_streaming_resource_info(
                ctx, LLAMA_STREAM_RESOURCE_PAGED_KV, index, &info);
        check(status == LLAMA_STREAM_OK,
                "streaming resource info failed at index " + std::to_string(index) +
                        ": " + std::to_string(status));
        counts[info.resource_id] = info.ref_count;
    }
    return counts;
}

llama_paged_kv_state paged_state(llama_context * ctx) {
    llama_paged_kv_state state{};
    const int32_t status = llama_context_paged_kv_state(ctx, &state);
    check(status == LLAMA_PAGED_KV_OK,
            "paged-KV state query failed: " + std::to_string(status));
    return state;
}

int32_t sequence_status(llama_context * ctx, llama_seq_id seq) {
    llama_paged_kv_sequence_info info{};
    return llama_context_paged_kv_sequence_info(ctx, seq, &info);
}

llama_paged_kv_sequence_info sequence_info(llama_context * ctx, llama_seq_id seq) {
    llama_paged_kv_sequence_info info{};
    const int32_t status = llama_context_paged_kv_sequence_info(ctx, seq, &info);
    check(status == LLAMA_PAGED_KV_OK,
            "sequence info failed for seq " + std::to_string(seq) +
                    ": " + std::to_string(status));
    return info;
}

void check_refs(
        llama_context * ctx,
        const std::map<uint64_t, uint32_t> & expected,
        const std::string & context) {
    const auto got = paged_ref_counts(ctx);
    check(got == expected, context + ": native refcounts differ");
}

int test_sequence_replace(const Fixture & fixture) {
    llama_context * ctx = fixture.open_context();
    BlockBuffer b10 = fixture.make_block(10);
    BlockBuffer b11 = fixture.make_block(11);
    BlockBuffer b12 = fixture.make_block(12);
    BlockBuffer b13 = fixture.make_block(13);
    BlockBuffer * blocks[] = {&b10, &b11, &b12, &b13};
    for (auto * block : blocks) {
        const auto desc = fixture.descriptor(*block);
        const int32_t status = llama_context_paged_kv_register_blocks(ctx, &desc, 1);
        check(status == LLAMA_PAGED_KV_OK,
                "A1 setup register failed for block " + std::to_string(block->id) +
                        ": " + std::to_string(status));
    }
    const uint64_t old_table[] = {10, 11};
    int32_t status = llama_context_paged_kv_set_sequence(ctx, 0, old_table, 2, 0, 1, 0);
    check(status == LLAMA_PAGED_KV_OK, "A1 setup bind failed: " + std::to_string(status));

    const std::map<uint64_t, uint32_t> old_refs{{10, 1}, {11, 1}, {12, 0}, {13, 0}};
    check_refs(ctx, old_refs, "A1 setup");
    check(paged_state(ctx).registered_blocks == 4, "A1 setup registered_blocks");
    check(paged_state(ctx).active_sequences == 1, "A1 setup active_sequences");
    check(paged_state(ctx).last_table_generation == 1, "A1 setup last_table_generation");

    const uint64_t new_table[] = {12, 13};
    long long success_at = -1;
    for (long long pass = 0; pass < 128; ++pass) {
        const auto result = call_with_allocation_failure(pass, [&]() {
            return llama_context_paged_kv_set_sequence(ctx, 0, new_table, 2, 0, 2, 1);
        });
        if (result.escaped) {
            throw TestFailure("A1 allocation failure escaped the C ABI at allocation " +
                    std::to_string(pass));
        }
        if (result.status == LLAMA_PAGED_KV_OK) {
            success_at = pass;
            break;
        }
        check(result.status == LLAMA_PAGED_KV_ALLOCATION_FAILED,
                "A1 unexpected status " + std::to_string(result.status) +
                        " at allocation " + std::to_string(pass));

        const auto info = sequence_info(ctx, 0);
        check(info.generation == 1 && info.n_blocks == 2 && info.capacity_tokens == 4 &&
                        info.committed_tokens == 0,
                "A1 sequence state changed after failed update at allocation " +
                        std::to_string(pass));
        check_refs(ctx, old_refs, "A1 failed update at allocation " + std::to_string(pass));
        const auto state = paged_state(ctx);
        check(state.registered_blocks == 4 && state.active_sequences == 1 &&
                        state.last_table_generation == 1,
                "A1 paged aggregate state changed after failed update at allocation " +
                        std::to_string(pass));
    }
    check(success_at >= 0, "A1 sequence replacement never succeeded within 128 allocations");
    const auto succeeded = sequence_info(ctx, 0);
    check(succeeded.generation == 2 && succeeded.n_blocks == 2 &&
                    succeeded.capacity_tokens == 4 && succeeded.committed_tokens == 0,
            "A1 successful replacement state mismatch");
    check_refs(ctx, std::map<uint64_t, uint32_t>{{10, 0}, {11, 0}, {12, 1}, {13, 1}},
            "A1 successful replacement");
    const auto final_state = paged_state(ctx);
    check(final_state.last_table_generation == 2 && final_state.active_sequences == 1,
            "A1 successful replacement aggregate state mismatch");
    std::printf("paged_kv_alloc_test: A1 replace failure points 0..%lld (success at allocation %lld)\n",
            success_at - 1, success_at);

    const int32_t remove_status = llama_context_paged_kv_remove_sequence(ctx, 0, 2);
    check(remove_status == LLAMA_PAGED_KV_OK,
            "A1 cleanup remove sequence failed: " + std::to_string(remove_status));
    check_refs(ctx, std::map<uint64_t, uint32_t>{{10, 0}, {11, 0}, {12, 0}, {13, 0}},
            "A1 cleanup after remove sequence");
    for (uint64_t id : {10ull, 11ull, 12ull, 13ull}) {
        const int32_t unregister = llama_context_paged_kv_unregister_block(ctx, id, 1);
        check(unregister == LLAMA_PAGED_KV_OK,
                "A1 cleanup unregister failed for block " + std::to_string(id) +
                        ": " + std::to_string(unregister));
    }
    check(paged_state(ctx).registered_blocks == 0, "A1 cleanup registered_blocks");
    llama_free(ctx);
    return 0;
}

int test_sequence_insert(const Fixture & fixture) {
    llama_context * ctx = fixture.open_context();
    BlockBuffer b20 = fixture.make_block(20);
    BlockBuffer b21 = fixture.make_block(21);
    for (BlockBuffer * block : {&b20, &b21}) {
        const auto desc = fixture.descriptor(*block);
        const int32_t status = llama_context_paged_kv_register_blocks(ctx, &desc, 1);
        check(status == LLAMA_PAGED_KV_OK,
                "A1 insert setup register failed: " + std::to_string(status));
    }
    const std::map<uint64_t, uint32_t> empty_refs{{20, 0}, {21, 0}};
    const uint64_t table[] = {20};
    long long success_at = -1;
    for (long long pass = 0; pass < 128; ++pass) {
        const auto result = call_with_allocation_failure(pass, [&]() {
            return llama_context_paged_kv_set_sequence(ctx, 0, table, 1, 0, 1, 0);
        });
        if (result.escaped) {
            throw TestFailure("A1 insert allocation failure escaped C ABI at allocation " +
                    std::to_string(pass));
        }
        if (result.status == LLAMA_PAGED_KV_OK) {
            success_at = pass;
            break;
        }
        check(result.status == LLAMA_PAGED_KV_ALLOCATION_FAILED,
                "A1 insert unexpected status " + std::to_string(result.status) +
                        " at allocation " + std::to_string(pass));
        check(sequence_status(ctx, 0) == LLAMA_PAGED_KV_MISSING_BLOCK,
                "A1 insert failure left sequence entry behind at allocation " +
                        std::to_string(pass));
        check_refs(ctx, empty_refs, "A1 insert failure at allocation " + std::to_string(pass));
        const auto state = paged_state(ctx);
        check(state.active_sequences == 0 && state.registered_blocks == 2 &&
                        state.last_table_generation == 0,
                "A1 insert failure changed aggregate state at allocation " +
                        std::to_string(pass));
    }
    check(success_at >= 0, "A1 sequence insert never succeeded within 128 allocations");
    const auto info = sequence_info(ctx, 0);
    check(info.generation == 1 && info.n_blocks == 1 && info.capacity_tokens == 2 &&
                    info.committed_tokens == 0,
            "A1 successful insert sequence state mismatch");
    check_refs(ctx, std::map<uint64_t, uint32_t>{{20, 1}, {21, 0}},
            "A1 successful insert");
    check(paged_state(ctx).last_table_generation == 1,
            "A1 successful insert last_table_generation mismatch");
    std::printf("paged_kv_alloc_test: A1 insert failure points 0..%lld (success at allocation %lld)\n",
            success_at - 1, success_at);
    check(llama_context_paged_kv_remove_sequence(ctx, 0, 1) == LLAMA_PAGED_KV_OK,
            "A1 insert cleanup remove sequence failed");
    check_refs(ctx, empty_refs, "A1 insert cleanup after remove sequence");
    for (uint64_t id : {20ull, 21ull}) {
        const int32_t unregister = llama_context_paged_kv_unregister_block(ctx, id, 1);
        check(unregister == LLAMA_PAGED_KV_OK,
                "A1 insert cleanup unregister failed for block " + std::to_string(id) +
                        ": " + std::to_string(unregister));
    }
    check(paged_state(ctx).registered_blocks == 0, "A1 insert cleanup registered_blocks");
    llama_free(ctx);
    return 0;
}

int test_multi_block_register(const Fixture & fixture) {
    llama_context * ctx = fixture.open_context();
    BlockBuffer b30 = fixture.make_block(30);
    BlockBuffer b31 = fixture.make_block(31);
    BlockBuffer b32 = fixture.make_block(32);
    BlockBuffer b33 = fixture.make_block(33);
    {
        const auto desc = fixture.descriptor(b30);
        const int32_t status = llama_context_paged_kv_register_blocks(ctx, &desc, 1);
        check(status == LLAMA_PAGED_KV_OK,
                "A2 baseline register failed: " + std::to_string(status));
    }
    const std::map<uint64_t, uint32_t> baseline{{30, 0}};
    check_refs(ctx, baseline, "A2 setup");
    check(paged_state(ctx).registered_blocks == 1, "A2 setup registered_blocks");

    llama_paged_kv_block batch[3] = {
            fixture.descriptor(b31), fixture.descriptor(b32), fixture.descriptor(b33)};
    long long success_at = -1;
    for (long long pass = 0; pass < 128; ++pass) {
        const auto result = call_with_allocation_failure(pass, [&]() {
            return llama_context_paged_kv_register_blocks(ctx, batch, 3);
        });
        if (result.escaped) {
            throw TestFailure("A2 allocation failure escaped C ABI at allocation " +
                    std::to_string(pass));
        }
        if (result.status == LLAMA_PAGED_KV_OK) {
            success_at = pass;
            break;
        }
        check(result.status == LLAMA_PAGED_KV_ALLOCATION_FAILED,
                "A2 unexpected status " + std::to_string(result.status) +
                        " at allocation " + std::to_string(pass));
        check(paged_state(ctx).registered_blocks == 1,
                "A2 failed registration left registered_blocks changed at allocation " +
                        std::to_string(pass));
        check_refs(ctx, baseline, "A2 failed registration at allocation " + std::to_string(pass));
        for (uint64_t id : {31ull, 32ull, 33ull}) {
            const int32_t probe = llama_context_paged_kv_unregister_block(ctx, id, 999);
            check(probe == LLAMA_PAGED_KV_MISSING_BLOCK,
                    "A2 failed registration left block " + std::to_string(id) +
                            " present at allocation " + std::to_string(pass) +
                            " (probe status " + std::to_string(probe) + ")");
        }
        const int32_t baseline_probe = llama_context_paged_kv_unregister_block(ctx, 30, 999);
        check(baseline_probe == LLAMA_PAGED_KV_STALE_GENERATION,
                "A2 failed registration damaged baseline block at allocation " +
                        std::to_string(pass));
    }
    check(success_at >= 0, "A2 multi-block registration never succeeded within 128 allocations");
    check(paged_state(ctx).registered_blocks == 4,
            "A2 successful registration registered_blocks mismatch");
    check_refs(ctx, std::map<uint64_t, uint32_t>{{30, 0}, {31, 0}, {32, 0}, {33, 0}},
            "A2 successful registration");
    std::printf("paged_kv_alloc_test: A2 multi-block failure points 0..%lld (success at allocation %lld)\n",
            success_at - 1, success_at);

    for (uint64_t id : {30ull, 31ull, 32ull, 33ull}) {
        const int32_t status = llama_context_paged_kv_unregister_block(ctx, id, 1);
        check(status == LLAMA_PAGED_KV_OK,
                "A2 cleanup unregister failed for block " + std::to_string(id) +
                        ": " + std::to_string(status));
    }
    check(paged_state(ctx).registered_blocks == 0, "A2 cleanup registered_blocks");
    check_refs(ctx, {}, "A2 cleanup");
    llama_free(ctx);
    return 0;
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
        std::printf("paged_kv_alloc_test: model geometry layers=%d heads=%d/%d embd=%d block_bytes=%zu\n",
                fixture.n_layer, fixture.n_head, fixture.n_head_kv, fixture.n_embd,
                fixture.block_bytes);

        // Successful baseline path without allocation failure injection.
        {
            llama_context * ctx = fixture.open_context();
            BlockBuffer b40 = fixture.make_block(40);
            BlockBuffer b41 = fixture.make_block(41);
            const auto d40 = fixture.descriptor(b40);
            const auto d41 = fixture.descriptor(b41);
            llama_paged_kv_block batch[2] = {d40, d41};
            check(llama_context_paged_kv_register_blocks(ctx, batch, 2) == LLAMA_PAGED_KV_OK,
                    "success baseline multi-block register failed");
            const uint64_t table[] = {40, 41};
            check(llama_context_paged_kv_set_sequence(ctx, 0, table, 2, 0, 1, 0) ==
                            LLAMA_PAGED_KV_OK,
                    "success baseline sequence set failed");
            check(sequence_info(ctx, 0).n_blocks == 2, "success baseline sequence info");
            check_refs(ctx, {{40, 1}, {41, 1}}, "success baseline refs");
            check(llama_context_paged_kv_remove_sequence(ctx, 0, 1) == LLAMA_PAGED_KV_OK,
                    "success baseline sequence remove failed");
            check(llama_context_paged_kv_unregister_block(ctx, 40, 1) == LLAMA_PAGED_KV_OK,
                    "success baseline unregister 40 failed");
            check(llama_context_paged_kv_unregister_block(ctx, 41, 1) == LLAMA_PAGED_KV_OK,
                    "success baseline unregister 41 failed");
            llama_free(ctx);
            std::printf("paged_kv_alloc_test: successful multi-block register + sequence update OK\n");
        }

        test_sequence_replace(fixture);
        test_sequence_insert(fixture);
        test_multi_block_register(fixture);
        std::printf("paged_kv_alloc_test: PASS\n");
        return 0;
    } catch (const std::exception & error) {
        disarm_fail();
        std::fprintf(stderr, "paged_kv_alloc_test: FAIL: %s\n", error.what());
        return 1;
    } catch (...) {
        disarm_fail();
        std::fprintf(stderr, "paged_kv_alloc_test: FAIL: unknown exception\n");
        return 1;
    }
}
