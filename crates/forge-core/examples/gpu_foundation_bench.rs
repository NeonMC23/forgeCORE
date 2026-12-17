//! Reproducible microbenchmark for the R12.0 provider-neutral GPU foundation.
//!
//! Usage:
//!   cargo run --quiet -p forge-core --example gpu_foundation_bench --locked
//!
//! Emits one JSON object on stdout. It requires a working CUDA driver
//! (`libcuda.so`) and CUDA GPU; CPU-only systems are not silently substituted.
//! Measurements cover allocation/release, external host registration, device
//! view creation, pinned/pageable H2D/D2H, D2D, H2H, synchronization/event
//! overhead, observation overhead and measured single-stream vs dual-stream
//! wall-clock behavior. Multi-stream wall-clock numbers are observations for
//! this device/driver only and do not claim deterministic overlap or kernels.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::error::Error;
use std::fmt::Write as _;
use std::slice;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::streaming::StreamingResourceKind;
use forge_core::{
    GpuBackend, GpuDeviceId, GpuMemoryAccess, GpuMemoryPlacement, GpuObservation, GpuRuntime,
    GpuStream, GpuStreamKind, GpuTransferDirection, GpuTransferRequest,
    GPU_RUNTIME_CONTRACT_VERSION,
};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

#[derive(Clone, Copy)]
struct Metric {
    iterations: usize,
    total_ns: u64,
    avg_ns: f64,
    min_ns: u64,
    max_ns: u64,
    p50_ns: u64,
    p95_ns: u64,
}

impl Metric {
    fn summarize(mut samples: Vec<u64>) -> Self {
        assert!(!samples.is_empty(), "metric requires at least one sample");
        samples.sort_unstable();
        let len = samples.len();
        let total_ns: u64 = samples.iter().sum();
        let p50_ns = samples[len / 2];
        let p95_ns = samples[((len * 95) / 100).min(len - 1)];
        Self {
            iterations: len,
            total_ns,
            avg_ns: total_ns as f64 / len as f64,
            min_ns: samples[0],
            max_ns: samples[len - 1],
            p50_ns,
            p95_ns,
        }
    }

    fn to_json(self) -> String {
        format!(
            "{{\"iterations\":{},\"total_ns\":{},\"avg_ns\":{:.2},\"min_ns\":{},\"max_ns\":{},\"p50_ns\":{},\"p95_ns\":{}}}",
            self.iterations,
            self.total_ns,
            self.avg_ns,
            self.min_ns,
            self.max_ns,
            self.p50_ns,
            self.p95_ns
        )
    }
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(31)))
        .collect()
}

fn json_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 8);
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            other if other.is_control() => {
                let _ = write!(output, "\\u{:04x}", other as u32);
            }
            other => output.push(other),
        }
    }
    output
}

fn cpu_model() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return "unknown".to_string();
    };
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("model name") {
            if let Some((_, value)) = value.split_once(':') {
                return value.trim().to_string();
            }
        }
    }
    "unknown".to_string()
}

fn option_f64_json(value: Option<f64>) -> String {
    match value {
        Some(number) if number.is_finite() => format!("{number:.6}"),
        _ => "null".to_string(),
    }
}

fn bandwidth_gbps(bytes: usize, duration_ns: u64) -> Option<f64> {
    if bytes == 0 || duration_ns == 0 {
        None
    } else {
        Some(bytes as f64 / (duration_ns as f64 / 1e9) / 1e9)
    }
}

struct AlignedHost {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedHost {
    fn new(size: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(size, align).expect("aligned layout");
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned host allocation failed");
        Self { ptr, layout }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr points to layout.size() initialized bytes for &mut self.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedHost {
    fn drop(&mut self) {
        // SAFETY: pointer/layout come from the matching alloc_zeroed.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

struct AllocBench {
    label: &'static str,
    bytes: usize,
    placement: GpuMemoryPlacement,
    allocate_ns: Metric,
    release_ns: Metric,
}

fn bench_allocations(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    placement: GpuMemoryPlacement,
    label: &'static str,
    bytes: usize,
    iterations: usize,
) -> Result<AllocBench, Box<dyn Error>> {
    for _ in 0..3 {
        let mut warmup = runtime.allocate(
            device,
            placement,
            bytes as u64,
            256,
            GpuMemoryAccess::ReadWrite,
        )?;
        warmup.release()?;
    }
    let mut allocate_samples = Vec::with_capacity(iterations);
    let mut release_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let mut buffer = runtime.allocate(
            device,
            placement,
            bytes as u64,
            256,
            GpuMemoryAccess::ReadWrite,
        )?;
        allocate_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        buffer.release()?;
        release_samples.push(start.elapsed().as_nanos() as u64);
    }
    Ok(AllocBench {
        label,
        bytes,
        placement,
        allocate_ns: Metric::summarize(allocate_samples),
        release_ns: Metric::summarize(release_samples),
    })
}

struct RegistrationBench {
    bytes: usize,
    iterations: usize,
    register_ns: Metric,
    unregister_ns: Metric,
}

fn bench_host_registration(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    bytes: usize,
    iterations: usize,
) -> Result<RegistrationBench, Box<dyn Error>> {
    let mut host = AlignedHost::new(bytes, 4096);
    for _ in 0..3 {
        let mut registration = runtime.register_host(device, host.as_mut_slice())?;
        registration.release()?;
    }
    let mut register_samples = Vec::with_capacity(iterations);
    let mut unregister_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let mut registration = runtime.register_host(device, host.as_mut_slice())?;
        register_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        registration.release()?;
        unregister_samples.push(start.elapsed().as_nanos() as u64);
    }
    Ok(RegistrationBench {
        bytes,
        iterations,
        register_ns: Metric::summarize(register_samples),
        unregister_ns: Metric::summarize(unregister_samples),
    })
}

fn bench_device_view(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    bytes: usize,
    iterations: usize,
) -> Result<RegistrationBench, Box<dyn Error>> {
    let mut base = runtime.allocate(
        device,
        GpuMemoryPlacement::DeviceLocal,
        bytes as u64,
        256,
        GpuMemoryAccess::ReadWrite,
    )?;
    let view_bytes = (bytes / 2) as u64;
    for _ in 0..3 {
        let mut view = base.device_view(0, view_bytes, GpuMemoryAccess::ReadOnly)?;
        view.release()?;
    }
    let mut create_samples = Vec::with_capacity(iterations);
    let mut release_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let mut view = base.device_view(0, view_bytes, GpuMemoryAccess::ReadOnly)?;
        create_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        view.release()?;
        release_samples.push(start.elapsed().as_nanos() as u64);
    }
    base.release()?;
    Ok(RegistrationBench {
        bytes,
        iterations,
        register_ns: Metric::summarize(create_samples),
        unregister_ns: Metric::summarize(release_samples),
    })
}

struct TransferBench {
    name: &'static str,
    direction: GpuTransferDirection,
    placement: GpuMemoryPlacement,
    bytes: usize,
    asynchronous: bool,
    pinned_host: bool,
    duration_ns: Metric,
    wait_ns: Metric,
    verified: bool,
}

impl TransferBench {
    fn to_json(&self) -> String {
        let median_bandwidth = bandwidth_gbps(self.bytes, self.duration_ns.p50_ns);
        format!(
            "{{\"name\":\"{}\",\"direction\":\"{}\",\"placement\":\"{}\",\"bytes\":{},\"iterations\":{},\"asynchronous\":{},\"pinned_host\":{},\"duration_ns\":{},\"wait_ns\":{},\"median_bandwidth_gbps\":{},\"verified\":{}}}",
            json_escape(self.name),
            direction_label(self.direction),
            placement_label(self.placement),
            self.bytes,
            self.duration_ns.iterations,
            self.asynchronous,
            self.pinned_host,
            self.duration_ns.to_json(),
            self.wait_ns.to_json(),
            option_f64_json(median_bandwidth),
            self.verified
        )
    }
}

fn direction_label(direction: GpuTransferDirection) -> &'static str {
    match direction {
        GpuTransferDirection::HostToDevice => "host_to_device",
        GpuTransferDirection::DeviceToHost => "device_to_host",
        GpuTransferDirection::DeviceToDevice => "device_to_device",
        GpuTransferDirection::HostToHost => "host_to_host",
    }
}

fn placement_label(placement: GpuMemoryPlacement) -> &'static str {
    match placement {
        GpuMemoryPlacement::HostPageable => "host_pageable",
        GpuMemoryPlacement::HostPinned => "host_pinned",
        GpuMemoryPlacement::DeviceLocal => "device_local",
        GpuMemoryPlacement::PeerDevice => "peer_device",
    }
}

fn bench_roundtrip(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    device: GpuDeviceId,
    placement: GpuMemoryPlacement,
    name_prefix: &'static str,
    bytes: usize,
    iterations: usize,
) -> Result<Vec<TransferBench>, Box<dyn Error>> {
    let data = pattern(bytes, 19);
    let mut host_in = runtime.allocate(
        device,
        placement,
        bytes as u64,
        64,
        GpuMemoryAccess::ReadWrite,
    )?;
    let mut host_out = runtime.allocate(
        device,
        placement,
        bytes as u64,
        64,
        GpuMemoryAccess::ReadWrite,
    )?;
    let mut device_a = runtime.allocate(
        device,
        GpuMemoryPlacement::DeviceLocal,
        bytes as u64,
        256,
        GpuMemoryAccess::ReadWrite,
    )?;
    host_in.write_host(0, &data)?;
    for _ in 0..2 {
        let up = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&host_in, 0, &device_a, 0, bytes as u64),
        )?;
        up.wait()?;
        let down = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&device_a, 0, &host_out, 0, bytes as u64),
        )?;
        down.wait()?;
    }
    let mut up_durations = Vec::with_capacity(iterations);
    let mut up_waits = Vec::with_capacity(iterations);
    let mut down_durations = Vec::with_capacity(iterations);
    let mut down_waits = Vec::with_capacity(iterations);
    let mut up_async = false;
    let mut up_pinned = false;
    let mut down_async = false;
    let mut down_pinned = false;
    for iteration in 0..iterations {
        let up = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&host_in, 0, &device_a, 0, bytes as u64),
        )?;
        if iteration == 0 {
            up_async = up.initial_report().asynchronous;
            up_pinned = up.initial_report().pinned_host;
            assert_eq!(up.direction(), GpuTransferDirection::HostToDevice);
        }
        let up_report = up.wait()?;
        up_durations.push(up_report.duration_ns);
        up_waits.push(up_report.wait_ns);
        let down = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&device_a, 0, &host_out, 0, bytes as u64),
        )?;
        if iteration == 0 {
            down_async = down.initial_report().asynchronous;
            down_pinned = down.initial_report().pinned_host;
            assert_eq!(down.direction(), GpuTransferDirection::DeviceToHost);
        }
        let down_report = down.wait()?;
        down_durations.push(down_report.duration_ns);
        down_waits.push(down_report.wait_ns);
    }
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied)?;
    let verified = copied == data;
    for buffer in [&mut host_in, &mut host_out, &mut device_a] {
        buffer.release()?;
    }
    let up_name = match placement {
        GpuMemoryPlacement::HostPinned => {
            if name_prefix == "throughput" {
                "pinned_h2d_32mib"
            } else {
                "pinned_h2d_1mib"
            }
        }
        _ => {
            if name_prefix == "throughput" {
                "pageable_h2d_32mib"
            } else {
                "pageable_h2d_1mib"
            }
        }
    };
    let down_name = match placement {
        GpuMemoryPlacement::HostPinned => {
            if name_prefix == "throughput" {
                "pinned_d2h_32mib"
            } else {
                "pinned_d2h_1mib"
            }
        }
        _ => {
            if name_prefix == "throughput" {
                "pageable_d2h_32mib"
            } else {
                "pageable_d2h_1mib"
            }
        }
    };
    Ok(vec![
        TransferBench {
            name: up_name,
            direction: GpuTransferDirection::HostToDevice,
            placement,
            bytes,
            asynchronous: up_async,
            pinned_host: up_pinned,
            duration_ns: Metric::summarize(up_durations),
            wait_ns: Metric::summarize(up_waits),
            verified,
        },
        TransferBench {
            name: down_name,
            direction: GpuTransferDirection::DeviceToHost,
            placement,
            bytes,
            asynchronous: down_async,
            pinned_host: down_pinned,
            duration_ns: Metric::summarize(down_durations),
            wait_ns: Metric::summarize(down_waits),
            verified,
        },
    ])
}

fn bench_d2d(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    device: GpuDeviceId,
    bytes: usize,
    iterations: usize,
) -> Result<TransferBench, Box<dyn Error>> {
    let data = pattern(bytes, 37);
    let mut upload_host = runtime.allocate_host_pinned(device, bytes as u64)?;
    let mut check_host = runtime.allocate_host_pinned(device, bytes as u64)?;
    let mut device_a = runtime.allocate_device(device, bytes as u64)?;
    let mut device_b = runtime.allocate_device(device, bytes as u64)?;
    upload_host.write_host(0, &data)?;
    runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(&upload_host, 0, &device_a, 0, bytes as u64),
        )?
        .wait()?;
    for _ in 0..2 {
        runtime
            .submit_transfer(
                stream,
                GpuTransferRequest::between(&device_a, 0, &device_b, 0, bytes as u64),
            )?
            .wait()?;
    }
    let mut durations = Vec::with_capacity(iterations);
    let mut waits = Vec::with_capacity(iterations);
    let mut asynchronous = false;
    for iteration in 0..iterations {
        let transfer = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&device_a, 0, &device_b, 0, bytes as u64),
        )?;
        if iteration == 0 {
            asynchronous = transfer.initial_report().asynchronous;
        }
        let report = transfer.wait()?;
        durations.push(report.duration_ns);
        waits.push(report.wait_ns);
    }
    runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(&device_b, 0, &check_host, 0, bytes as u64),
        )?
        .wait()?;
    let mut copied = vec![0u8; bytes];
    check_host.read_host(0, &mut copied)?;
    let verified = copied == data;
    for buffer in [
        &mut upload_host,
        &mut check_host,
        &mut device_a,
        &mut device_b,
    ] {
        buffer.release()?;
    }
    Ok(TransferBench {
        name: "device_to_device_32mib",
        direction: GpuTransferDirection::DeviceToDevice,
        placement: GpuMemoryPlacement::DeviceLocal,
        bytes,
        asynchronous,
        pinned_host: false,
        duration_ns: Metric::summarize(durations),
        wait_ns: Metric::summarize(waits),
        verified,
    })
}

fn bench_h2h(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    device: GpuDeviceId,
    bytes: usize,
    iterations: usize,
) -> Result<TransferBench, Box<dyn Error>> {
    let data = pattern(bytes, 61);
    let mut source = runtime.allocate(
        device,
        GpuMemoryPlacement::HostPageable,
        bytes as u64,
        64,
        GpuMemoryAccess::ReadWrite,
    )?;
    let mut destination = runtime.allocate(
        device,
        GpuMemoryPlacement::HostPageable,
        bytes as u64,
        64,
        GpuMemoryAccess::ReadWrite,
    )?;
    source.write_host(0, &data)?;
    for _ in 0..2 {
        runtime
            .submit_transfer(
                stream,
                GpuTransferRequest::between(&source, 0, &destination, 0, bytes as u64),
            )?
            .wait()?;
    }
    let mut durations = Vec::with_capacity(iterations);
    let mut waits = Vec::with_capacity(iterations);
    let mut asynchronous = false;
    for iteration in 0..iterations {
        let transfer = runtime.submit_transfer(
            stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, bytes as u64),
        )?;
        if iteration == 0 {
            asynchronous = transfer.initial_report().asynchronous;
        }
        let report = transfer.wait()?;
        durations.push(report.duration_ns);
        waits.push(report.wait_ns);
    }
    let mut copied = vec![0u8; bytes];
    destination.read_host(0, &mut copied)?;
    let verified = copied == data;
    source.release()?;
    destination.release()?;
    Ok(TransferBench {
        name: "host_to_host_32mib",
        direction: GpuTransferDirection::HostToHost,
        placement: GpuMemoryPlacement::HostPageable,
        bytes,
        asynchronous,
        pinned_host: false,
        duration_ns: Metric::summarize(durations),
        wait_ns: Metric::summarize(waits),
        verified,
    })
}

struct SyncEventBench {
    stream_synchronize_idle_ns: Metric,
    event_create_ns: Metric,
    event_destroy_ns: Metric,
    event_record_ns: Metric,
    event_synchronize_ns: Metric,
    event_query_completed_ns: Metric,
    fence_record_ns: Metric,
    fence_wait_ns: Metric,
}

fn bench_sync_and_events(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
) -> Result<SyncEventBench, Box<dyn Error>> {
    let stream = runtime.create_stream(device, GpuStreamKind::Compute)?;
    for _ in 0..10 {
        let _ = stream.synchronize()?;
    }
    let mut stream_sync_samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let start = Instant::now();
        let _ = stream.synchronize()?;
        stream_sync_samples.push(start.elapsed().as_nanos() as u64);
    }

    let mut create_samples = Vec::with_capacity(128);
    let mut destroy_samples = Vec::with_capacity(128);
    for _ in 0..128 {
        let start = Instant::now();
        let mut event = runtime.create_event(device)?;
        create_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        event.destroy()?;
        destroy_samples.push(start.elapsed().as_nanos() as u64);
    }

    let mut record_samples = Vec::with_capacity(128);
    let mut event_sync_samples = Vec::with_capacity(128);
    for _ in 0..128 {
        let mut event = runtime.create_event(device)?;
        let start = Instant::now();
        event.record(&stream)?;
        record_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        let _ = event.synchronize()?;
        event_sync_samples.push(start.elapsed().as_nanos() as u64);
        event.destroy()?;
    }

    let mut completed_event = runtime.create_event(device)?;
    completed_event.record(&stream)?;
    let _ = completed_event.synchronize()?;
    let mut query_samples = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let start = Instant::now();
        let _ = completed_event.query()?;
        query_samples.push(start.elapsed().as_nanos() as u64);
    }
    completed_event.destroy()?;

    let mut fence_record_samples = Vec::with_capacity(64);
    let mut fence_wait_samples = Vec::with_capacity(64);
    for _ in 0..64 {
        let start = Instant::now();
        let fence = stream.record_fence()?;
        fence_record_samples.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        let _ = fence.wait()?;
        fence_wait_samples.push(start.elapsed().as_nanos() as u64);
    }
    drop(stream);
    Ok(SyncEventBench {
        stream_synchronize_idle_ns: Metric::summarize(stream_sync_samples),
        event_create_ns: Metric::summarize(create_samples),
        event_destroy_ns: Metric::summarize(destroy_samples),
        event_record_ns: Metric::summarize(record_samples),
        event_synchronize_ns: Metric::summarize(event_sync_samples),
        event_query_completed_ns: Metric::summarize(query_samples),
        fence_record_ns: Metric::summarize(fence_record_samples),
        fence_wait_ns: Metric::summarize(fence_wait_samples),
    })
}

impl SyncEventBench {
    fn to_json(&self) -> String {
        format!(
            "{{\"stream_synchronize_idle_ns\":{},\"event_create_ns\":{},\"event_destroy_ns\":{},\"event_record_ns\":{},\"event_synchronize_ns\":{},\"event_query_completed_ns\":{},\"fence_record_ns\":{},\"fence_wait_ns\":{}}}",
            self.stream_synchronize_idle_ns.to_json(),
            self.event_create_ns.to_json(),
            self.event_destroy_ns.to_json(),
            self.event_record_ns.to_json(),
            self.event_synchronize_ns.to_json(),
            self.event_query_completed_ns.to_json(),
            self.fence_record_ns.to_json(),
            self.fence_wait_ns.to_json()
        )
    }
}

struct ObservationBench {
    observe_ns: Metric,
    stats_ns: Metric,
    snapshot: GpuObservation,
}

fn bench_observation(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
) -> Result<ObservationBench, Box<dyn Error>> {
    let mut resource = runtime.allocate_device(device, 4 * MIB as u64)?;
    let binding = runtime.bind_streaming_resource(&resource, StreamingResourceKind::Dense)?;
    let stream = runtime.create_stream(device, GpuStreamKind::Compute)?;
    let mut event = runtime.create_event(device)?;
    for _ in 0..2 {
        let _ = runtime.observe()?;
        let _ = runtime.stats()?;
    }
    let mut observe_samples = Vec::with_capacity(32);
    let mut snapshot = None;
    for _ in 0..32 {
        let start = Instant::now();
        let observation = runtime.observe()?;
        observe_samples.push(start.elapsed().as_nanos() as u64);
        snapshot = Some(observation);
    }
    let mut stats_samples = Vec::with_capacity(128);
    for _ in 0..128 {
        let start = Instant::now();
        let _ = runtime.stats()?;
        stats_samples.push(start.elapsed().as_nanos() as u64);
    }
    event.destroy()?;
    drop(stream);
    drop(binding);
    resource.release()?;
    Ok(ObservationBench {
        observe_ns: Metric::summarize(observe_samples),
        stats_ns: Metric::summarize(stats_samples),
        snapshot: snapshot.expect("observation sample"),
    })
}

impl ObservationBench {
    fn to_json(&self) -> String {
        let snapshot = &self.snapshot;
        format!(
            "{{\"observe_ns\":{},\"stats_ns\":{},\"snapshot\":{{\"devices\":{},\"resources\":{},\"streams\":{},\"bindings\":{},\"stats_inflight_operations\":{},\"stats_current_owned_bytes\":{}}}}}",
            self.observe_ns.to_json(),
            self.stats_ns.to_json(),
            snapshot.devices.len(),
            snapshot.resources.len(),
            snapshot.streams.len(),
            snapshot.bindings.len(),
            snapshot.stats.inflight_operations,
            snapshot.stats.current_owned_bytes
        )
    }
}

struct MultiStreamBench {
    bytes_per_copy: usize,
    iterations: usize,
    single_wall_ns: Metric,
    dual_wall_ns: Metric,
    single_copy_duration_sum_ns: Metric,
    dual_copy_duration_sum_ns: Metric,
    verified: bool,
}

impl MultiStreamBench {
    fn single_effective_gbps(&self) -> Option<f64> {
        bandwidth_gbps(self.bytes_per_copy * 2, self.single_wall_ns.p50_ns)
    }

    fn dual_effective_gbps(&self) -> Option<f64> {
        bandwidth_gbps(self.bytes_per_copy * 2, self.dual_wall_ns.p50_ns)
    }

    fn wall_speedup(&self) -> Option<f64> {
        if self.dual_wall_ns.p50_ns == 0 {
            None
        } else {
            Some(self.single_wall_ns.p50_ns as f64 / self.dual_wall_ns.p50_ns as f64)
        }
    }

    fn wall_reduction_percent(&self) -> Option<f64> {
        if self.single_wall_ns.p50_ns == 0 {
            None
        } else {
            Some(
                (1.0 - self.dual_wall_ns.p50_ns as f64 / self.single_wall_ns.p50_ns as f64) * 100.0,
            )
        }
    }

    fn to_json(&self) -> String {
        let observed_reduction = self.dual_wall_ns.p50_ns < self.single_wall_ns.p50_ns;
        format!(
            "{{\"bytes_per_copy\":{},\"iterations\":{},\"single_stream_wall_ns\":{},\"dual_stream_wall_ns\":{},\"single_stream_copy_duration_sum_ns\":{},\"dual_stream_copy_duration_sum_ns\":{},\"single_stream_effective_gbps\":{},\"dual_stream_effective_gbps\":{},\"measured_wall_speedup\":{},\"wall_reduction_percent\":{},\"observed_wall_time_reduction\":{},\"verified\":{},\"interpretation\":\"Measured host wall-clock behavior for two independent copies on this device/driver; no deterministic overlap, concurrent kernel execution or bandwidth guarantee is claimed.\"}}",
            self.bytes_per_copy,
            self.iterations,
            self.single_wall_ns.to_json(),
            self.dual_wall_ns.to_json(),
            self.single_copy_duration_sum_ns.to_json(),
            self.dual_copy_duration_sum_ns.to_json(),
            option_f64_json(self.single_effective_gbps()),
            option_f64_json(self.dual_effective_gbps()),
            option_f64_json(self.wall_speedup()),
            option_f64_json(self.wall_reduction_percent()),
            observed_reduction,
            self.verified
        )
    }
}

fn bench_multi_stream(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    bytes: usize,
    iterations: usize,
) -> Result<MultiStreamBench, Box<dyn Error>> {
    let data_a = pattern(bytes, 13);
    let data_b = pattern(bytes, 91);
    let mut source_a = runtime.allocate_host_pinned(device, bytes as u64)?;
    let mut source_b = runtime.allocate_host_pinned(device, bytes as u64)?;
    let mut destination_a = runtime.allocate_device(device, bytes as u64)?;
    let mut destination_b = runtime.allocate_device(device, bytes as u64)?;
    let mut check_a = runtime.allocate_host_pinned(device, bytes as u64)?;
    let mut check_b = runtime.allocate_host_pinned(device, bytes as u64)?;
    source_a.write_host(0, &data_a)?;
    source_b.write_host(0, &data_b)?;
    let single_stream = runtime.create_stream(device, GpuStreamKind::Transfer)?;
    let stream_a = runtime.create_stream(device, GpuStreamKind::Transfer)?;
    let stream_b = runtime.create_stream(device, GpuStreamKind::Transfer)?;

    for _ in 0..2 {
        let first = runtime.submit_transfer(
            &single_stream,
            GpuTransferRequest::between(&source_a, 0, &destination_a, 0, bytes as u64),
        )?;
        let second = runtime.submit_transfer(
            &single_stream,
            GpuTransferRequest::between(&source_b, 0, &destination_b, 0, bytes as u64),
        )?;
        first.wait()?;
        second.wait()?;
    }
    for _ in 0..2 {
        let first = runtime.submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&source_a, 0, &destination_a, 0, bytes as u64),
        )?;
        let second = runtime.submit_transfer(
            &stream_b,
            GpuTransferRequest::between(&source_b, 0, &destination_b, 0, bytes as u64),
        )?;
        first.wait()?;
        second.wait()?;
    }

    let mut single_wall = Vec::with_capacity(iterations);
    let mut single_copy_sums = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let first = runtime.submit_transfer(
            &single_stream,
            GpuTransferRequest::between(&source_a, 0, &destination_a, 0, bytes as u64),
        )?;
        let second = runtime.submit_transfer(
            &single_stream,
            GpuTransferRequest::between(&source_b, 0, &destination_b, 0, bytes as u64),
        )?;
        let first_report = first.wait()?;
        let second_report = second.wait()?;
        single_wall.push(start.elapsed().as_nanos() as u64);
        single_copy_sums.push(first_report.duration_ns + second_report.duration_ns);
    }

    let mut dual_wall = Vec::with_capacity(iterations);
    let mut dual_copy_sums = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let first = runtime.submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&source_a, 0, &destination_a, 0, bytes as u64),
        )?;
        let second = runtime.submit_transfer(
            &stream_b,
            GpuTransferRequest::between(&source_b, 0, &destination_b, 0, bytes as u64),
        )?;
        let first_report = first.wait()?;
        let second_report = second.wait()?;
        dual_wall.push(start.elapsed().as_nanos() as u64);
        dual_copy_sums.push(first_report.duration_ns + second_report.duration_ns);
    }

    runtime
        .submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&destination_a, 0, &check_a, 0, bytes as u64),
        )?
        .wait()?;
    runtime
        .submit_transfer(
            &stream_b,
            GpuTransferRequest::between(&destination_b, 0, &check_b, 0, bytes as u64),
        )?
        .wait()?;
    let mut copied_a = vec![0u8; bytes];
    let mut copied_b = vec![0u8; bytes];
    check_a.read_host(0, &mut copied_a)?;
    check_b.read_host(0, &mut copied_b)?;
    let verified = copied_a == data_a && copied_b == data_b;

    drop(single_stream);
    drop(stream_a);
    drop(stream_b);
    for buffer in [
        &mut source_a,
        &mut source_b,
        &mut destination_a,
        &mut destination_b,
        &mut check_a,
        &mut check_b,
    ] {
        buffer.release()?;
    }
    Ok(MultiStreamBench {
        bytes_per_copy: bytes,
        iterations,
        single_wall_ns: Metric::summarize(single_wall),
        dual_wall_ns: Metric::summarize(dual_wall),
        single_copy_duration_sum_ns: Metric::summarize(single_copy_sums),
        dual_copy_duration_sum_ns: Metric::summarize(dual_copy_sums),
        verified,
    })
}

fn device_info_json(info: &forge_core::GpuDeviceInfo) -> String {
    let backend = match info.backend {
        GpuBackend::Cpu => "cpu",
        GpuBackend::Cuda => "cuda",
    };
    format!(
        "{{\"device_index\":{},\"backend\":\"{}\",\"backend_name\":\"{}\",\"kind\":\"{:?}\",\"state\":\"{:?}\",\"ordinal\":{},\"initialized\":{},\"available\":{},\"healthy\":{},\"total_bytes\":{},\"free_bytes\":{},\"capabilities_bits\":{},\"compute_major\":{},\"compute_minor\":{},\"driver_version\":{},\"name\":\"{}\",\"description\":\"{}\",\"uuid\":\"{}\"}}",
        info.id.index(),
        backend,
        json_escape(&info.backend_name),
        info.kind,
        info.state,
        info.ordinal,
        info.initialized,
        info.available,
        info.healthy,
        info.total_bytes,
        info.free_bytes,
        info.capabilities.bits(),
        info.compute_major,
        info.compute_minor,
        info.driver_version,
        json_escape(&info.name),
        json_escape(&info.description),
        json_escape(&info.uuid)
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    if !cfg!(target_os = "linux") {
        return Err("gpu_foundation_bench currently requires Linux /proc data".into());
    }
    let runtime = GpuRuntime::new()?;
    let driver = runtime.driver_info()?;
    if !driver.available {
        return Err(
            "CUDA driver (libcuda.so) is not available; this benchmark requires a real CUDA device"
                .into(),
        );
    }
    let devices = runtime.devices()?;
    let cuda = devices
        .iter()
        .find(|device| device.backend == GpuBackend::Cuda && device.available)
        .cloned()
        .ok_or("no available CUDA device discovered")?;
    let initialized = runtime.initialize_device(cuda.id)?;
    if !initialized.initialized {
        return Err("CUDA device initialization failed".into());
    }
    let memory = runtime.device_memory(cuda.id)?;

    let mut allocations = Vec::new();
    for (placement, label) in [
        (GpuMemoryPlacement::HostPageable, "host_pageable"),
        (GpuMemoryPlacement::HostPinned, "host_pinned"),
        (GpuMemoryPlacement::DeviceLocal, "device_local"),
    ] {
        allocations.push(bench_allocations(
            &runtime,
            cuda.id,
            placement,
            label,
            4 * MIB,
            64,
        )?);
    }
    let host_registration = bench_host_registration(&runtime, cuda.id, 4 * MIB, 48)?;
    let device_view = bench_device_view(&runtime, cuda.id, 4 * MIB, 64)?;

    let transfer_stream = runtime.create_stream(cuda.id, GpuStreamKind::Transfer)?;
    let mut transfers = Vec::new();
    for (placement, bytes, iterations, prefix) in [
        (GpuMemoryPlacement::HostPinned, MIB, 21usize, "latency"),
        (
            GpuMemoryPlacement::HostPinned,
            32 * MIB,
            9usize,
            "throughput",
        ),
        (GpuMemoryPlacement::HostPageable, MIB, 21usize, "latency"),
        (
            GpuMemoryPlacement::HostPageable,
            32 * MIB,
            9usize,
            "throughput",
        ),
    ] {
        transfers.extend(bench_roundtrip(
            &runtime,
            &transfer_stream,
            cuda.id,
            placement,
            prefix,
            bytes,
            iterations,
        )?);
    }
    transfers.push(bench_d2d(&runtime, &transfer_stream, cuda.id, 32 * MIB, 9)?);
    transfers.push(bench_h2h(&runtime, &transfer_stream, cuda.id, 32 * MIB, 9)?);
    drop(transfer_stream);

    let sync_events = bench_sync_and_events(&runtime, cuda.id)?;
    let observation = bench_observation(&runtime, cuda.id)?;
    let multi_stream = bench_multi_stream(&runtime, cuda.id, 16 * MIB, 9)?;

    let final_devices = runtime.devices()?;
    let final_stats = runtime.stats()?;
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);

    let allocations_json: Vec<String> = allocations
        .iter()
        .map(|bench| {
            format!(
                "{{\"label\":\"{}\",\"placement\":\"{}\",\"bytes\":{},\"allocate_ns\":{},\"release_ns\":{}}}",
                bench.label,
                placement_label(bench.placement),
                bench.bytes,
                bench.allocate_ns.to_json(),
                bench.release_ns.to_json()
            )
        })
        .collect();
    let transfers_json: Vec<String> = transfers.iter().map(TransferBench::to_json).collect();
    let devices_json: Vec<String> = final_devices.iter().map(device_info_json).collect();

    println!("{{");
    println!(
        "  \"schema_version\": 1,\n  \"benchmark\": \"gpu_foundation\",\n  \"contract_version\": {},\n  \"timestamp_unix_secs\": {},\n  \"host\": {{\"cpu\": \"{}\"}},",
        GPU_RUNTIME_CONTRACT_VERSION,
        timestamp,
        json_escape(&cpu_model())
    );
    println!(
        "  \"driver\": {{\"available\": {}, \"version\": {}}},",
        driver.available, driver.version
    );
    println!("  \"devices\": [{}],", devices_json.join(","));
    println!(
        "  \"selected_device\": {{\"device_index\": {}, \"memory_free_bytes_before\": {}, \"memory_total_bytes_before\": {}, \"memory_free_bytes_after\": {}, \"memory_total_bytes_after\": {}}},",
        cuda.id.index(),
        memory.free_bytes,
        memory.total_bytes,
        runtime.device_memory(cuda.id)?.free_bytes,
        runtime.device_memory(cuda.id)?.total_bytes
    );
    println!("  \"allocations\": [{}],", allocations_json.join(","));
    println!(
        "  \"registrations\": {{\"host_register\": {{\"bytes\": {}, \"iterations\": {}, \"register_ns\": {}, \"unregister_ns\": {}}}, \"device_view\": {{\"bytes\": {}, \"iterations\": {}, \"create_ns\": {}, \"release_ns\": {}}}}},",
        host_registration.bytes,
        host_registration.iterations,
        host_registration.register_ns.to_json(),
        host_registration.unregister_ns.to_json(),
        device_view.bytes,
        device_view.iterations,
        device_view.register_ns.to_json(),
        device_view.unregister_ns.to_json()
    );
    println!("  \"transfers\": [{}],", transfers_json.join(","));
    println!("  \"sync_and_events\": {},", sync_events.to_json());
    println!("  \"observation\": {},", observation.to_json());
    println!("  \"multi_stream\": {},", multi_stream.to_json());
    println!(
        "  \"final_stats\": {{\"allocation_requests\": {}, \"allocation_successes\": {}, \"allocation_failures\": {}, \"releases\": {}, \"current_owned_bytes\": {}, \"high_water_owned_bytes\": {}, \"current_registered_bytes\": {}, \"high_water_registered_bytes\": {}, \"transfer_requests\": {}, \"transfer_completed\": {}, \"transfer_failed\": {}, \"transfer_bytes\": {}, \"async_transfer_requests\": {}, \"sync_transfer_requests\": {}, \"lease_acquires\": {}, \"lease_releases\": {}, \"active_leases\": {}, \"bindings_created\": {}, \"bindings_released\": {}, \"active_bindings\": {}, \"streams_created\": {}, \"streams_destroyed\": {}, \"events_created\": {}, \"events_destroyed\": {}, \"inflight_operations\": {}}},",
        final_stats.allocation_requests,
        final_stats.allocation_successes,
        final_stats.allocation_failures,
        final_stats.releases,
        final_stats.current_owned_bytes,
        final_stats.high_water_owned_bytes,
        final_stats.current_registered_bytes,
        final_stats.high_water_registered_bytes,
        final_stats.transfer_requests,
        final_stats.transfer_completed,
        final_stats.transfer_failed,
        final_stats.transfer_bytes,
        final_stats.async_transfer_requests,
        final_stats.sync_transfer_requests,
        final_stats.lease_acquires,
        final_stats.lease_releases,
        final_stats.active_leases,
        final_stats.bindings_created,
        final_stats.bindings_released,
        final_stats.active_bindings,
        final_stats.streams_created,
        final_stats.streams_destroyed,
        final_stats.events_created,
        final_stats.events_destroyed,
        final_stats.inflight_operations
    );
    println!("  \"notes\": [");
    println!("    \"All measurements ran against the real CUDA driver API via libcuda.so; no CUDA toolkit, nvcc or libcudart runtime was used by this example.\",");
    println!("    \"Pinned host transfers use asynchronous driver copies with GPA event timing; pageable host transfers are synchronous driver copies and H2H is a synchronous host memmove.\",");
    println!(
        "    \"Transfers verify copied bytes for correctness once per measured configuration.\","
    );
    println!("    \"Sync/event and observation timings are host microbenchmarks and include safe Rust wrapper overhead.\",");
    println!("    \"Multi-stream wall-clock observations cover independent pinned H2D copies only and do not claim kernel execution, deterministic overlap or sustained model throughput.\"");
    println!("  ]");
    println!("}}");
    Ok(())
}
