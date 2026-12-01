//! Print the registered ggml backends and devices for the active native build.
//!
//! Usage:
//! ```text
//! FORGE_LLAMA_DIR=/path/to/native cargo run -p forge-core --example devices
//! ```
//!
//! This is a read-only diagnostic. It does not load a model or allocate device
//! memory beyond the registry snapshot.

fn main() {
    let backends = forge_core::registered_backends();
    println!("backends:");
    for backend in &backends {
        println!("  {} devices={}", backend.name, backend.device_count);
    }
    let devices = forge_core::enumerate_devices();
    println!("devices:");
    for device in &devices {
        println!(
            "  [{}] {:?} name={:?} desc={:?} free={} total={} id={:?} async={} events={} host_buffer={} mmap={}",
            device.index,
            device.device_type,
            device.name,
            device.description,
            device.memory_free,
            device.memory_total,
            device.device_id,
            device.caps.supports_async_compute(),
            device.caps.supports_events(),
            device.caps.supports_host_buffer(),
            device.caps.supports_mmap(),
        );
    }
    println!(
        "gpu_offload={} max_devices={}",
        forge_core::supports_gpu_offload(),
        forge_core::max_devices()
    );
}
