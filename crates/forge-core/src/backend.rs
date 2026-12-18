//! Owned ggml backend handle.
//!
//! [`Backend`] owns one `ggml_backend_t` (a CPU backend, a CUDA backend,
//! ...) and frees it on drop. Tensors and graphs borrow it; cloning a
//! `Backend` shares the underlying instance. Like all ForgeCore handles,
//! it is `!Send + !Sync` (it contains a raw pointer), so backends stay on
//! the thread that opened them.

use crate::device::{self, DeviceInfo, DeviceType};
use crate::error::{Error, Result};
use std::ptr;
use std::rc::Rc;

/// Reference-counted backend instance behind [`Backend`] and [`Tensor`](crate::tensor::Tensor).
pub(crate) struct BackendInner {
    raw: *mut forge_sys::ggml_backend,
    device_type: DeviceType,
    name: String,
}

impl Drop for BackendInner {
    fn drop(&mut self) {
        // SAFETY: raw came from a successful ggml init call, is freed
        // exactly once (Drop on the shared owner), and no Tensor outlives
        // the Rc, so no use-after-free is possible.
        unsafe { forge_sys::ggml_backend_free(self.raw) };
    }
}

impl BackendInner {
    pub(crate) fn ensure_execution_allowed(&self) -> Result<()> {
        ensure_device_execution_allowed(self.device_type)
    }
}

pub(crate) fn ensure_device_execution_allowed(device_type: DeviceType) -> Result<()> {
    if device_type != DeviceType::Cpu && crate::gpu::safety::process_restart_required() {
        return Err(Error::backend(
            "process GPU safety state is quarantined; restart the process",
        ));
    }
    Ok(())
}

/// An owned ggml backend (compute device context).
#[derive(Clone)]
pub struct Backend {
    inner: Rc<BackendInner>,
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Backend")
            .field("name", &self.inner.name)
            .field("device_type", &self.inner.device_type)
            .finish_non_exhaustive()
    }
}

impl Backend {
    /// Open the CPU backend (registry lookup, `ggml_backend_cpu_init` fallback).
    pub fn open_cpu() -> Result<Self> {
        device::ensure_registry();
        // SAFETY: NULL params select defaults; a NULL return means
        // "no backend", which we check.
        let mut raw =
            unsafe { forge_sys::ggml_backend_init_by_type(forge_sys::dev_type::CPU, ptr::null()) };
        if raw.is_null() {
            // SAFETY: no arguments; NULL return checked below.
            raw = unsafe { forge_sys::ggml_backend_cpu_init() };
        }
        if raw.is_null() {
            return Err(Error::backend("CPU backend initialization failed"));
        }
        Ok(Self {
            inner: Rc::new(BackendInner {
                raw,
                device_type: DeviceType::Cpu,
                name: "CPU".to_string(),
            }),
        })
    }

    /// Open the backend for a device previously returned by
    /// [`enumerate_devices`](crate::device::enumerate_devices).
    pub fn open_device(info: &DeviceInfo) -> Result<Self> {
        device::ensure_registry();
        if info.index >= device::device_count() {
            return Err(Error::invalid(format!(
                "stale device index {} (registry holds {})",
                info.index,
                device::device_count()
            )));
        }
        ensure_device_execution_allowed(info.device_type)?;
        // SAFETY: index is bounds-checked, so the device handle is valid;
        // NULL params select defaults; NULL returns are checked.
        unsafe {
            let dev = forge_sys::ggml_backend_dev_get(info.index);
            if dev.is_null() {
                return Err(Error::backend(format!(
                    "device {} ({}) vanished from the registry",
                    info.index, info.name
                )));
            }
            let raw = forge_sys::ggml_backend_dev_init(dev, ptr::null());
            if raw.is_null() {
                return Err(Error::backend(format!(
                    "backend initialization failed for device {} ({})",
                    info.index, info.name
                )));
            }
            Ok(Self {
                inner: Rc::new(BackendInner {
                    raw,
                    device_type: info.device_type,
                    name: info.name.clone(),
                }),
            })
        }
    }

    /// Set the worker thread count. Only valid on the CPU backend.
    pub fn set_cpu_threads(&self, n_threads: u32) -> Result<()> {
        if self.inner.device_type != DeviceType::Cpu {
            return Err(Error::unsupported(
                "thread count can only be set on the CPU backend",
            ));
        }
        if n_threads == 0 {
            return Err(Error::invalid("thread count must be at least 1"));
        }
        let n_threads = std::os::raw::c_int::try_from(n_threads)
            .map_err(|_| Error::invalid("thread count too large"))?;
        // SAFETY: raw is a live CPU backend (type-checked above) and the
        // call takes no pointers.
        unsafe { forge_sys::ggml_backend_cpu_set_n_threads(self.inner.raw, n_threads) };
        Ok(())
    }

    /// Kind of device this backend runs on.
    pub fn device_type(&self) -> DeviceType {
        self.inner.device_type
    }

    /// Backend display name (from the device snapshot, or `"CPU"`).
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Whether this is the CPU backend (native guid comparison;
    /// total, NULL-safe). Only CPU backends implement graph plans.
    pub fn is_cpu(&self) -> bool {
        // SAFETY: raw is a live backend; the check reads its guid.
        unsafe { forge_sys::ggml_backend_is_cpu(self.inner.raw) }
    }

    /// Block until all work queued on this backend completes. The
    /// native wrapper NULL-checks the interface pointer, so this is
    /// total (a no-op on synchronous backends such as CPU).
    ///
    /// After a process-wide GPU safety quarantine this becomes a no-op for
    /// non-CPU backends: the native synchronize call is void/abort-prone and
    /// the R15 safety contract requires refusing it after quarantine.
    pub fn synchronize(&self) {
        if self.inner.ensure_execution_allowed().is_err() {
            return;
        }
        // SAFETY: raw is a live backend.
        unsafe { forge_sys::ggml_backend_synchronize(self.inner.raw) };
    }

    /// Resolve this backend to its registry [`DeviceInfo`].
    ///
    /// Matches the backend's device handle against the registry by
    /// pointer; fails only if the device vanished (practically
    /// unreachable — the registry outlives every backend).
    pub fn device(&self) -> Result<DeviceInfo> {
        device::ensure_registry();
        // SAFETY: raw is live, so its device handle is valid; the
        // registry scan below only compares pointers.
        let dev = unsafe { forge_sys::ggml_backend_get_device(self.inner.raw) };
        let count = device::device_count();
        for index in 0..count {
            // SAFETY: index < dev_count.
            let candidate = unsafe { forge_sys::ggml_backend_dev_get(index) };
            if candidate == dev {
                return device::snapshot(index);
            }
        }
        Err(Error::backend(
            "backend device is not in the registry".to_string(),
        ))
    }

    /// This backend's default buffer type (borrowed; owned by the
    /// backend itself, so it cannot outlive `&self`). Every backend
    /// at the pin returns its context-owned type here (never NULL —
    /// the same trust [`Tensor::empty`](crate::tensor::Tensor::empty)
    /// already places via context allocation, which dereferences it
    /// unconditionally).
    pub fn default_buffer_type(&self) -> crate::buffer::BufferType<'_> {
        // SAFETY: raw is live; the returned buft is owned by the
        // backend and stays valid while `self` is borrowed.
        let buft = unsafe { forge_sys::ggml_backend_get_default_buffer_type(self.inner.raw) };
        crate::buffer::BufferType::from_raw(buft)
    }

    /// Map a native graph-compute status code to its message.
    pub(crate) fn status_message(status: std::os::raw::c_int) -> String {
        // SAFETY: the lookup only reads a static table.
        unsafe {
            std::ffi::CStr::from_ptr(forge_sys::ggml_status_to_string(status))
                .to_string_lossy()
                .into_owned()
        }
    }

    pub(crate) fn from_inner(inner: Rc<BackendInner>) -> Self {
        Self { inner }
    }

    pub(crate) fn raw(&self) -> *mut forge_sys::ggml_backend {
        self.inner.raw
    }

    pub(crate) fn inner(&self) -> &Rc<BackendInner> {
        &self.inner
    }

    pub(crate) fn ensure_execution_allowed(&self) -> Result<()> {
        self.inner.ensure_execution_allowed()
    }
}
