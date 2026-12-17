// Minimal CUDA Runtime API smoke program for R12.1.1 toolkit verification.
// Compiled/run only by scripts/cuda_backend_check.py runtime-smoke.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(call)                                                                                 \
    do {                                                                                         \
        cudaError_t err__ = (call);                                                              \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", int(err__),                   \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                         \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

int main() {
    int count = 0;
    CK(cudaGetDeviceCount(&count));
    std::printf("device_count=%d\n", count);
    if (count < 1) {
        std::fprintf(stderr, "no CUDA device found\n");
        return 2;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device_name=%s\n", prop.name);
    std::printf("compute_capability=%d.%d\n", prop.major, prop.minor);
    std::printf("total_global_mem_bytes=%zu\n", prop.totalGlobalMem);
    int runtime_version = 0;
    int driver_version = 0;
    CK(cudaRuntimeGetVersion(&runtime_version));
    CK(cudaDriverGetVersion(&driver_version));
    std::printf("runtime_version=%d\n", runtime_version);
    std::printf("driver_version=%d\n", driver_version);

    const size_t bytes = 1u << 20;
    std::vector<unsigned char> host(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        host[i] = static_cast<unsigned char>((i * 31 + 7) & 0xff);
    }
    void * device_ptr = nullptr;
    CK(cudaMalloc(&device_ptr, bytes));
    CK(cudaMemcpy(device_ptr, host.data(), bytes, cudaMemcpyHostToDevice));
    std::vector<unsigned char> output(bytes, 0);
    CK(cudaMemcpy(output.data(), device_ptr, bytes, cudaMemcpyDeviceToHost));
    CK(cudaDeviceSynchronize());
    const bool matched = std::memcmp(host.data(), output.data(), bytes) == 0;
    CK(cudaFree(device_ptr));
    std::printf("allocation_transfer_sync_ok=%s\n", matched ? "true" : "false");
    std::printf("transfer_bytes=%zu\n", bytes);
    return matched ? 0 : 3;
}
