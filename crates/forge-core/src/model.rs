//! Model loading and metadata via libllama.
//!
//! [`Model`] owns one `llama_model` (weights + metadata for a `.gguf`
//! file) through a shared handle: cloning a `Model` shares the native
//! model (as with [`Backend`](crate::backend::Backend)), and every
//! [`Context`](crate::context::Context) holds a share so the model
//! always outlives its contexts. Loads default to CPU (see
//! [`GpuLayers::Cpu`]); GPU offload is opt-in through [`ModelOptions`]
//! and is refused with an explicit error when no GPU device is
//! available — never silently executed on the CPU.

use crate::device::{self, DeviceInfo};
use crate::error::{Error, Result};
use crate::expert::{
    map_expert_status, parse_model_expert_info, parse_tensor_expert_desc, ExpertTensorInfo,
    ModelExpertInfo, EXPERT_CONTRACT_VERSION,
};
use crate::gpu::safety::{
    self, GpuFailure, GpuFailureCounters, GpuModelSafetyObservation, GpuRecoveryRequirement,
    GpuScopeHealth,
};
use crate::residency::{ModelLifetimeState, ResidencyError, RESIDENCY_CONTRACT_VERSION};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::ptr;
use std::rc::Rc;

/// Prompt kept from the pre-pivot validation notes so future real-model
/// fixtures can reference one canonical diagnostic input.
pub const QWEN25_DIAGNOSTIC_PROMPT: &str = "hi, what's 2+2=?";

/// Token IDs of [`QWEN25_DIAGNOSTIC_PROMPT`] under the recorded Qwen2.5
/// tokenizer. Valid only for that tokenizer; a fixture placeholder, not
/// a contract.
pub const QWEN25_DIAGNOSTIC_PROMPT_IDS: [u32; 9] = [6023, 11, 1128, 594, 220, 17, 10, 17, 19884];

/// Discard ggml/llama log output (used by tests for expected failures).
unsafe extern "C" fn log_sink(_level: c_int, _text: *const c_char, _user: *mut std::ffi::c_void) {}

/// Silence (`true`) or restore (`false`) ggml/llama log output.
///
/// Process-global, like the upstream log callback itself.
pub fn set_log_quiet(quiet: bool) {
    let callback: forge_sys::ggml_log_callback = quiet
        .then_some(log_sink as unsafe extern "C" fn(c_int, *const c_char, *mut std::ffi::c_void));
    // SAFETY: the callback only ignores its arguments; NULL user data is
    // never dereferenced.
    unsafe { forge_sys::llama_log_set(callback, ptr::null_mut()) };
}

/// Shared ownership of one native model behind [`Model`] and [`Context`](crate::context::Context).
pub(crate) struct ModelSafety {
    pub(crate) failure: Option<GpuFailure>,
    pub(crate) failures: u64,
    pub(crate) quarantined_contexts: u32,
    pub(crate) operations_retained: u64,
    pub(crate) resources_quarantined: u64,
}

/// Single-owner lease for model-level GPU expert streaming.
///
/// Native expert resources and bindings are model-scoped while the safe
/// [`crate::Context`] store is context-scoped. Exactly one context may own the
/// model-level GPU expert lifecycle at a time; other live contexts may still
/// decode against the bound model slots but cannot open a second store.
#[derive(Default)]
pub(crate) struct GpuExpertStreamingOwner {
    owner_context_id: std::cell::Cell<Option<u64>>,
}

impl GpuExpertStreamingOwner {
    fn acquire(&self, context_id: u64) -> std::result::Result<(), crate::gpu::GpuError> {
        match self.owner_context_id.get() {
            None => {
                self.owner_context_id.set(Some(context_id));
                Ok(())
            }
            Some(owner) if owner == context_id => Ok(()),
            Some(owner) => Err(crate::gpu::GpuError::Busy(format!(
                "model-level GPU expert streaming is already owned by context {owner}; only one owner context is supported per model"
            ))),
        }
    }

    fn release(&self, context_id: u64) {
        if self.owner_context_id.get() == Some(context_id) {
            self.owner_context_id.set(None);
        }
    }
}

pub(crate) struct ModelInner {
    raw: *mut forge_sys::llama_model,
    pub(crate) streaming: std::cell::RefCell<crate::streaming::ModelStreamingStore>,
    pub(crate) gpu_capable: bool,
    pub(crate) gpu_expert_streaming_owner: GpuExpertStreamingOwner,
    pub(crate) safety: std::cell::RefCell<ModelSafety>,
}

impl ModelInner {
    pub(crate) fn acquire_gpu_expert_streaming_owner(
        &self,
        context_id: u64,
    ) -> std::result::Result<(), crate::gpu::GpuError> {
        self.gpu_expert_streaming_owner.acquire(context_id)
    }

    pub(crate) fn release_gpu_expert_streaming_owner(&self, context_id: u64) {
        self.gpu_expert_streaming_owner.release(context_id);
    }

    pub(crate) fn mark_context_quarantined(&self, failure: &GpuFailure) {
        let mut safety = self.safety.borrow_mut();
        if safety.failure.is_none() {
            safety.failure = Some(failure.clone());
            safety.failures = safety.failures.saturating_add(1);
        }
        safety.quarantined_contexts = safety.quarantined_contexts.saturating_add(1);
    }

    pub(crate) fn is_quarantined(&self) -> bool {
        self.safety.borrow().failure.is_some()
    }
}

impl Drop for ModelInner {
    fn drop(&mut self) {
        if self.safety.borrow().failure.is_some()
            || (self.gpu_capable && safety::process_restart_required())
        {
            // Quarantined GPU model: never free native weights while work may
            // still reference them. Ownership remains until process exit.
            return;
        }
        // SAFETY: raw came from a successful load, is freed exactly once
        // (Drop on the shared owner), and no Context outlives the Rc.
        unsafe { forge_sys::llama_model_free(self.raw) };
    }
}

/// How many model layers to offload to GPU devices (upstream
/// `n_gpu_layers`).
///
/// Upstream clamps positive counts to the model's layer count (plus the
/// output layer) and treats any negative value as "all layers"; this
/// enum exposes exactly those three meanings with no other values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpuLayers {
    /// Keep every layer on the CPU (`n_gpu_layers = 0`). The default:
    /// plain ForgeCore loads never touch a GPU unless asked.
    #[default]
    Cpu,
    /// Offload the first `n` layers (plus output-layer handling
    /// upstream) to the selected devices. `Count(0)` is `Cpu`.
    Count(u32),
    /// Offload all layers (`n_gpu_layers = -1`).
    All,
}

impl GpuLayers {
    fn as_native(self) -> Result<i32> {
        match self {
            Self::Cpu => Ok(0),
            Self::All => Ok(-1),
            Self::Count(n) => i32::try_from(n)
                .map_err(|_| Error::invalid(format!("gpu layer count {n} exceeds i32::MAX"))),
        }
    }
}

/// How to split offloaded layers across multiple GPU devices
/// (upstream `llama_split_mode`).
///
/// The default is [`SplitMode::Layer`], matching the upstream default —
/// not [`SplitMode::None`] — so default ForgeCore loads pass upstream
/// exactly the parameters they always have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SplitMode {
    /// Single GPU: the whole model goes to [`ModelOptions::main_gpu`].
    None,
    /// Split layers (and KV cache) across the selected devices.
    #[default]
    Layer,
    /// Split layers across devices, with tensor parallelism where the
    /// backend supports it.
    Row,
    /// Tensor parallelism across devices. Upstream rejects this mode
    /// for architectures without an implementation (a native load
    /// failure), and requires at least one device even when
    /// [`GpuLayers::Cpu`] is selected.
    Tensor,
}

impl SplitMode {
    fn as_native(self) -> i32 {
        match self {
            Self::None => forge_sys::split_mode::NONE,
            Self::Layer => forge_sys::split_mode::LAYER,
            Self::Row => forge_sys::split_mode::ROW,
            Self::Tensor => forge_sys::split_mode::TENSOR,
        }
    }
}

/// How the model file is mapped into memory (upstream
/// `llama_load_mode`, mmap/mlock subset).
///
/// The default is [`ModelLoadMode::Auto`], matching the upstream
/// default, which additionally lets upstream disable mmap for devices
/// without mmap support. Explicit modes bypass that per-device
/// resolution; requesting mmap where the platform lacks it makes
/// upstream warn and load without mmap rather than fail. Upstream's
/// `LLAMA_LOAD_MODE_DIRECT_IO` has no variant here and cannot be
/// selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ModelLoadMode {
    /// Upstream default: mmap where supported, resolved per device.
    #[default]
    Auto,
    /// No memory mapping; read tensor data through plain I/O.
    NoMmap,
    /// Memory-map the model file.
    Mmap,
    /// Memory-map the model file without whole-file prefaulting.
    ///
    /// This selects the documented `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH`
    /// native patch. Pages fault in on demand; the mapping and tensor
    /// pointers remain valid exactly as for [`Self::Mmap`].
    MmapNoPrefetch,
    /// Lock the model in RAM (without mmap).
    Mlock,
    /// Memory-map the model and lock the mapping in RAM.
    MmapMlock,
}

impl ModelLoadMode {
    fn as_native(self) -> i32 {
        match self {
            Self::Auto => forge_sys::load_mode::AUTO,
            Self::NoMmap => forge_sys::load_mode::NONE,
            Self::Mmap => forge_sys::load_mode::MMAP,
            Self::MmapNoPrefetch => forge_sys::load_mode::MMAP_NO_PREFETCH,
            Self::Mlock => forge_sys::load_mode::MLOCK,
            Self::MmapMlock => forge_sys::load_mode::MMAP_MLOCK,
        }
    }
}

/// Exact file-backed mapping metadata for one model tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMappingInfo {
    pub name: String,
    pub file_backed: bool,
    /// Mapping index among the model's own file mappings.
    pub mapping_index: Option<u32>,
    /// Total mapping size in bytes.
    pub mapping_size: u64,
    /// Tensor data offset within the mapping.
    pub offset: u64,
    /// Tensor data size in bytes.
    pub size: u64,
    /// OS page size used for page bounds.
    pub page_size: u64,
    /// Page-aligned start offset within the mapping.
    pub page_start: u64,
    /// Page-aligned end offset within the mapping (may round past the
    /// mapping file size; release clamps it).
    pub page_end: u64,
    /// Stable within the loaded model; `None` when not file-backed.
    pub mapping_id: Option<u64>,
    /// Changes when the model/mapping set is recreated.
    pub mapping_generation: Option<u64>,
    pub file_path: Option<String>,
    pub file_size: Option<u64>,
}

/// Status of one bounded pre-dispatch residency sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PageSampleStatus {
    Complete,
    Partial,
    #[default]
    Unknown,
    Unsupported,
    Stale,
    Missing,
    Error,
}

/// Page residency sampled through native `mincore()` for one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PageSample {
    pub requested_pages: u64,
    pub sampled_pages: u64,
    /// Pages intentionally not observed after the range cap, budget, or
    /// strategy exclusions are accounted separately.
    pub unsampled_pages: u64,
    /// Pages skipped because a fresh complete observation existed and the
    /// selected strategy was `Targeted`.
    pub skipped_pages: u64,
    /// Pages not observed because the per-execution budget was exhausted.
    pub budget_excluded_pages: u64,
    pub fresh_sampled_pages: u64,
    pub reused_pages: u64,
    pub resident_pages: u64,
    pub nonresident_pages: u64,
    pub unknown_pages: u64,
    /// Pages whose native observation failed. Distinct from unknown.
    pub failed_pages: u64,
    pub page_size: u64,
    pub max_pages: u64,
    pub mapping_id: u64,
    pub mapping_generation: u64,
    pub mapping_size: u64,
    pub sampled_at_sequence: u64,
    pub tensor_offset: u64,
    pub tensor_size: u64,
    pub page_start: u64,
    pub page_end: u64,
    pub truncated: bool,
    pub error: u32,
    pub status: PageSampleStatus,
}

/// Outcome of a tensor-scoped page release request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageReleaseResult {
    /// Page bytes submitted to `madvise`; not proof that RSS dropped.
    pub released_bytes: u64,
    /// Page bytes skipped because an unselected tensor shares them.
    pub skipped_shared_bytes: u64,
    /// Selected tensors that are not file-backed.
    pub non_file_backed_tensors: u64,
    /// Unique selected tensors that are file-backed.
    pub selected_tensors: u64,
}

/// Validate a caller-supplied `tensor_split` array's shape and values.
/// Length is checked against the effective device count by the caller.
fn validate_tensor_split_values(split: &[f32]) -> Result<()> {
    if split.is_empty() {
        return Err(Error::invalid(
            "tensor_split must not be empty; use None for the default split",
        ));
    }
    if split.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(Error::invalid(
            "tensor_split entries must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Validate caller-supplied host-resident tensor patterns before any native
/// call. Regex syntax is compiled by the native loader; this bounds list
/// length and rejects patterns that cannot be passed safely across the C ABI.
fn validate_host_resident_tensor_patterns(patterns: &[String]) -> Result<()> {
    const MAX_PATTERNS: usize = 4096;
    const MAX_PATTERN_BYTES: usize = 4096;
    if patterns.len() > MAX_PATTERNS {
        return Err(Error::invalid(format!(
            "host-resident tensor pattern list has {} entries; at most {MAX_PATTERNS} are supported",
            patterns.len()
        )));
    }
    for (index, pattern) in patterns.iter().enumerate() {
        if pattern.is_empty() {
            return Err(Error::invalid(format!(
                "host-resident tensor pattern {index} is empty"
            )));
        }
        if pattern.len() > MAX_PATTERN_BYTES {
            return Err(Error::invalid(format!(
                "host-resident tensor pattern {index} is {} bytes; at most {MAX_PATTERN_BYTES} are supported",
                pattern.len()
            )));
        }
        if pattern.as_bytes().contains(&0) {
            return Err(Error::invalid(format!(
                "host-resident tensor pattern {index} contains an interior NUL"
            )));
        }
    }
    Ok(())
}

/// Model loading options.
///
/// `#[non_exhaustive]` so later phases can add options without breaking
/// callers. Every field defaults to the pre-offload behavior: CPU-only,
/// upstream default split/load modes, default device selection.
///
/// ## Offload model
///
/// - `gpu_layers` selects CPU execution, a layer count, or all layers.
/// - `devices` selects which registry devices take offloaded layers:
///   `None` keeps upstream's default selection (RPC servers first, then
///   GPUs, then integrated GPUs only when no discrete GPU exists; CPU
///   and accelerator devices skipped), while `Some(list)` passes the
///   listed devices to upstream verbatim in the given order — including
///   CPU devices, which upstream accepts. Indices are resolved against
///   the live registry at load time; duplicates are allowed.
/// - `tensor_split` (`None` = split by free memory; all-zero = likewise)
///   gives per-device proportions and must carry at least one entry per
///   effective device.
/// - `main_gpu` indexes the effective device list and is only read by
///   upstream under [`SplitMode::None`]; otherwise it is ignored.
/// - `load_mode` requests mmap/mlock behavior (see [`ModelLoadMode`]).
///
/// ## Failure behavior
///
/// Validation runs before any native call, so misconfiguration never
/// reaches upstream: bad layer counts, empty or ill-valued splits,
/// empty device lists, unknown device indices, and out-of-range
/// `main_gpu` (under [`SplitMode::None`]) are [`Error::invalid`].
/// Requesting GPU layers under default device selection while
/// [`supports_gpu_offload`](crate::device::supports_gpu_offload) is
/// false is [`Error::unsupported`] — upstream would otherwise load the
/// model and silently run it on the CPU. A NULL return from upstream
/// (bad file, tensor-split mode on an unsupported architecture, ...)
/// stays a plain model error.
///
/// What is *not* decided here: which devices to prefer, how many layers
/// fit a memory budget, when to evict or re-split, or any multi-GPU
/// orchestration. That policy belongs to RAMforge; this API only binds
/// the native knobs.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct ModelOptions {
    /// Validate model tensor data while loading (slower, safer).
    pub check_tensors: bool,
    /// How many layers to offload to the selected devices.
    pub gpu_layers: GpuLayers,
    /// How to split offloaded layers across devices.
    pub split_mode: SplitMode,
    /// Index into the effective device list used for the whole model
    /// under [`SplitMode::None`]; ignored by upstream otherwise.
    pub main_gpu: usize,
    /// Per-device offload proportions (`None` = split by free memory).
    /// Must hold at least one entry per effective device: per listed
    /// device for explicit [`ModelOptions::devices`], per registry
    /// device under default selection (a safe over-approximation, since
    /// the default selection is a subset of the registry).
    pub tensor_split: Option<Vec<f32>>,
    /// Devices to offload to, resolved by index at load time (`None` =
    /// upstream default selection).
    pub devices: Option<Vec<DeviceInfo>>,
    /// How the model file is mapped into memory.
    pub load_mode: ModelLoadMode,
    /// Whether to use upstream's extra CPU buffer types (weight repacking).
    ///
    /// `None` preserves the upstream default (enabled). `Some(false)` keeps
    /// quantized weights in the file-backed mapping instead of building an
    /// anonymous repacked copy. This lowers anonymous residency at the cost
    /// of slower CPU kernels for the affected quantization types.
    pub use_extra_bufts: Option<bool>,
    /// Regex patterns for model tensor names that must stay in host (CPU)
    /// memory instead of the offloaded device model buffer.
    ///
    /// Caller-owned placement policy: ForgeCore validates only the pattern
    /// shape (non-empty, NUL-free, at most 4096 entries) and forwards the
    /// list as native `tensor_buft_overrides` with the CPU buffer type.
    /// Layer device assignment and GPU execution are unchanged; callers that
    /// combine this with native GPU MoE caching keep routed expert weights in
    /// host memory and let the context cache hot experts on the device.
    /// Empty (the default) preserves the original loader behavior.
    pub host_resident_tensor_patterns: Vec<String>,
}

impl ModelOptions {
    /// Disable upstream CPU weight repacking so quantized weights stay in
    /// the file-backed mapping. Execution uses the generic kernels.
    pub fn without_cpu_weight_repacking(mut self) -> Self {
        self.use_extra_bufts = Some(false);
        self
    }

    /// Keep tensors matching the supplied regex patterns in host (CPU)
    /// memory instead of the offloaded device model buffer.
    pub fn with_host_resident_tensor_patterns(
        mut self,
        patterns: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.host_resident_tensor_patterns = patterns.into_iter().map(Into::into).collect();
        self
    }
}

/// One layer's read-only tensor inventory for a staging prototype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerStagingPlan {
    pub layer: u32,
    pub tensors: Vec<TensorStorageInfo>,
    pub total_bytes: u64,
}

/// One model tensor and the backend buffer that owns it.
///
/// Names and buffer identity are copied values. `buffer_index` is stable for
/// this loaded model and groups tensors sharing one native allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorStorageInfo {
    pub name: String,
    pub buffer_type: String,
    pub device_name: String,
    pub type_name: String,
    pub layer: Option<u32>,
    pub buffer_index: u32,
    pub is_host: bool,
    pub file_backed: bool,
    pub tensor_bytes: u64,
    pub tensor_offset: Option<u64>,
    pub buffer_bytes: u64,
}

/// An owned libllama model (`.gguf` weights + metadata).
///
/// Cheap to clone (shares the native model); `!Send + !Sync` like all
/// ForgeCore handles.
#[derive(Clone)]
pub struct Model {
    inner: Rc<ModelInner>,
}

impl Model {
    /// Load a `.gguf` model from `path` onto the CPU with default options.
    ///
    /// Returns [`Error`] (no abort) when the file is missing, unreadable,
    /// or not a valid model.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_options(path, &ModelOptions::default())
    }

    /// Load a `.gguf` model from `path` with explicit [`ModelOptions`].
    ///
    /// See [`ModelOptions`] for the offload model and failure behavior.
    /// The default options load exactly as before: CPU-only with
    /// upstream's default split mode, load mode, and device selection.
    pub fn load_with_options(path: &Path, options: &ModelOptions) -> Result<Self> {
        device::ensure_registry();
        let path = path
            .to_str()
            .ok_or_else(|| Error::invalid("model path is not UTF-8"))?;
        let path_c = CString::new(path)
            .map_err(|_| Error::invalid("model path contains an interior NUL"))?;
        let registry_count = device::device_count();
        validate_host_resident_tensor_patterns(&options.host_resident_tensor_patterns)?;
        let n_gpu_layers = options.gpu_layers.as_native()?;
        if n_gpu_layers != 0 && safety::process_restart_required() {
            return Err(Error::context(
                "process GPU safety state is quarantined; restart the process before loading a GPU model",
            ));
        }
        if let Some(split) = options.tensor_split.as_deref() {
            validate_tensor_split_values(split)?;
        }
        // Resolve an explicit device list to NULL-terminated
        // registry-borrowed handles. This runs even for CPU loads: an
        // out-of-range index must never reach upstream as a handle.
        let mut device_handles: Option<Vec<forge_sys::ggml_backend_dev_t>> = match &options.devices
        {
            None => None,
            Some(list) => {
                if list.is_empty() {
                    return Err(Error::invalid(
                        "device list must not be empty; use None for default device selection",
                    ));
                }
                let mut handles = Vec::with_capacity(list.len() + 1);
                for info in list {
                    if info.index >= registry_count {
                        return Err(Error::invalid(format!(
                            "stale device index {} (registry holds {})",
                            info.index, registry_count
                        )));
                    }
                    // SAFETY: index is bounds-checked, so the handle is
                    // valid for the registry's (process-wide) lifetime.
                    handles.push(unsafe { forge_sys::ggml_backend_dev_get(info.index) });
                }
                handles.push(ptr::null_mut());
                Some(handles)
            }
        };
        // Effective device count for the checks below: exact for an
        // explicit list, a safe over-approximation (the whole registry)
        // under default selection.
        let effective_devices = match &device_handles {
            Some(handles) => handles.len() - 1,
            None => registry_count,
        };
        if let Some(split) = options.tensor_split.as_deref() {
            if split.len() < effective_devices {
                return Err(Error::invalid(format!(
                    "tensor_split has {} entries for {} devices",
                    split.len(),
                    effective_devices
                )));
            }
        }
        // Upstream only reads main_gpu under SPLIT_MODE_NONE, so only
        // then is it bounds-checked: anything else must load exactly as
        // upstream would (ignoring the field).
        if options.split_mode == SplitMode::None && options.main_gpu >= effective_devices {
            return Err(Error::invalid(format!(
                "main GPU index {} out of range ({} devices)",
                options.main_gpu, effective_devices
            )));
        }
        let main_gpu = i32::try_from(options.main_gpu).map_err(|_| {
            Error::invalid(format!("main GPU index {} too large", options.main_gpu))
        })?;
        // No silent CPU fallback: with default device selection and no
        // GPU device present, upstream would load successfully and run
        // on the CPU. Refuse instead. An explicit device list is the
        // caller's own selection and passes through verbatim.
        if n_gpu_layers != 0 && device_handles.is_none() && !device::supports_gpu_offload() {
            let what = match options.gpu_layers {
                GpuLayers::All => "all layers".to_string(),
                GpuLayers::Count(n) => format!("{n} layers"),
                GpuLayers::Cpu => unreachable!("n_gpu_layers != 0 implies offload was requested"),
            };
            return Err(Error::unsupported(format!(
                "GPU offload of {what} requested but no GPU device is available \
                 (llama_supports_gpu_offload is false)"
            )));
        }
        // Host-resident tensor overrides are caller-owned patterns paired with
        // the default CPU buffer type. String storage and the NULL-terminated
        // override array must remain alive until the native loader returns.
        let host_pattern_cstrings: Vec<CString> = options
            .host_resident_tensor_patterns
            .iter()
            .map(|pattern| {
                CString::new(pattern.as_str()).map_err(|_| {
                    Error::invalid("host-resident tensor pattern contains an interior NUL")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut host_buft_overrides: Vec<forge_sys::llama_model_tensor_buft_override> =
            Vec::with_capacity(host_pattern_cstrings.len() + 1);
        if !host_pattern_cstrings.is_empty() {
            // SAFETY: no arguments; returns the process-global CPU buffer type.
            let cpu_buft = unsafe { forge_sys::ggml_backend_cpu_buffer_type() };
            if cpu_buft.is_null() {
                return Err(Error::model(
                    "native CPU buffer type is unavailable for host-resident tensor placement",
                ));
            }
            for pattern in &host_pattern_cstrings {
                host_buft_overrides.push(forge_sys::llama_model_tensor_buft_override {
                    pattern: pattern.as_ptr(),
                    buft: cpu_buft,
                });
            }
            host_buft_overrides.push(forge_sys::llama_model_tensor_buft_override {
                pattern: ptr::null(),
                buft: ptr::null_mut(),
            });
        }
        // SAFETY: default params are valid by construction; the path
        // pointer is a live NUL-terminated string; device handles are
        // bounds-checked and NULL-terminated; the split slice outlives
        // the call and holds at least one entry per effective device
        // (upstream copies it during load); override strings/array outlive
        // the call; NULL return (load failure) is checked.
        unsafe {
            let mut params = forge_sys::llama_model_default_params();
            params.n_gpu_layers = n_gpu_layers;
            params.split_mode = options.split_mode.as_native();
            params.load_mode = options.load_mode.as_native();
            params.main_gpu = main_gpu;
            params.check_tensors = options.check_tensors;
            params.use_extra_bufts = options.use_extra_bufts.unwrap_or(params.use_extra_bufts);
            params.tensor_buft_overrides = if host_buft_overrides.is_empty() {
                ptr::null()
            } else {
                host_buft_overrides.as_ptr().cast()
            };
            params.tensor_split = options
                .tensor_split
                .as_deref()
                .map_or(ptr::null(), <[f32]>::as_ptr);
            params.devices = device_handles
                .as_mut()
                .map_or(ptr::null_mut(), |handles| handles.as_mut_ptr());
            let raw = forge_sys::llama_model_load_from_file(path_c.as_ptr(), params);
            if raw.is_null() {
                return Err(Error::model(format!("failed to load model from {path}")));
            }
            Ok(Self {
                inner: Rc::new(ModelInner {
                    raw,
                    streaming: std::cell::RefCell::new(
                        crate::streaming::ModelStreamingStore::default(),
                    ),
                    gpu_capable: n_gpu_layers != 0,
                    gpu_expert_streaming_owner: GpuExpertStreamingOwner::default(),
                    safety: std::cell::RefCell::new(ModelSafety {
                        failure: None,
                        failures: 0,
                        quarantined_contexts: 0,
                        operations_retained: 0,
                        resources_quarantined: 0,
                    }),
                }),
            })
        }
    }

    /// Total parameter count.
    pub fn n_params(&self) -> u64 {
        // SAFETY: raw is a live model; pure getter.
        unsafe { forge_sys::llama_model_n_params(self.inner.raw) }
    }

    /// Vocabulary size (token count).
    pub fn vocab_size(&self) -> Result<u32> {
        // SAFETY: raw is a live model; NULL vocab is checked.
        unsafe {
            let vocab = forge_sys::llama_model_get_vocab(self.inner.raw);
            if vocab.is_null() {
                return Err(Error::model("model has no vocabulary"));
            }
            let n = forge_sys::llama_vocab_n_tokens(vocab);
            u32_from_upstream("vocabulary size", n)
        }
    }

    /// Human-readable model description (architecture, type, file type).
    ///
    /// Owned copy; upstream's buffer is never exposed.
    pub fn description(&self) -> Result<String> {
        let mut buf = vec![0u8; 256];
        loop {
            // SAFETY: buf points to buf.len() live bytes; upstream
            // snprintf semantics return the would-be length.
            let ret = unsafe {
                forge_sys::llama_model_desc(
                    self.inner.raw,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                )
            };
            if ret < 0 {
                return Err(Error::model("model description failed"));
            }
            let need = ret as usize + 1;
            if need <= buf.len() {
                buf.truncate(ret as usize);
                return String::from_utf8(buf)
                    .map_err(|_| Error::model("model description is not UTF-8"));
            }
            if need > 1 << 20 {
                return Err(Error::model("model description too large"));
            }
            buf.resize(need, 0);
        }
    }

    /// Model weight size in bytes, as accounted by upstream.
    pub fn size_bytes(&self) -> u64 {
        // SAFETY: raw is a live model; pure getter.
        unsafe { forge_sys::llama_model_size(self.inner.raw) }
    }

    /// Native residency contract version. Must match the forge-sys build.
    pub fn residency_contract_version() -> u32 {
        // SAFETY: no arguments; pure ABI capability getter.
        let version = unsafe { forge_sys::llama_model_residency_contract_version() };
        debug_assert_eq!(version, RESIDENCY_CONTRACT_VERSION);
        version
    }

    /// Process-local identity for this loaded model instance.
    pub fn instance_id(&self) -> u64 {
        // SAFETY: raw is a live model; pure getter.
        unsafe { forge_sys::llama_model_instance_id(self.inner.raw) }
    }

    /// Native context/execution facts. `quiescent` is a point-in-time
    /// non-blocking observation, not future-reuse proof.
    pub fn lifetime_state(&self) -> Result<ModelLifetimeState> {
        let mut raw = forge_sys::llama_model_lifetime_state::default();
        // SAFETY: raw is a live model; out points to writable storage.
        let rc = unsafe { forge_sys::llama_model_lifetime_state(self.inner.raw, &mut raw) };
        if rc != 0 {
            return Err(Error::model("native model lifetime query failed"));
        }
        if raw.instance_id == 0 {
            return Err(Error::model("native model returned a zero instance id"));
        }
        Ok(ModelLifetimeState {
            instance_id: raw.instance_id,
            active_contexts: raw.active_contexts,
            inflight_contexts: raw.inflight_contexts,
            quiescent: raw.quiescent != 0,
        })
    }

    /// Bounded operation-safety observation for this model instance. Read-only;
    /// available after a safety quarantine.
    pub fn safety_observation(&self) -> GpuModelSafetyObservation {
        let safety = self.inner.safety.borrow();
        let process = safety::process_safety_observation();
        let affected_by_process = self.inner.gpu_capable && process.restart_required;
        let quarantined = safety.failure.is_some() || affected_by_process;
        let health = if quarantined {
            GpuScopeHealth::Quarantined
        } else {
            GpuScopeHealth::Healthy
        };
        let failure = safety.failure.clone().or(if affected_by_process {
            process.failure
        } else {
            None
        });
        GpuModelSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            instance_id: self.instance_id(),
            health,
            recovery: if quarantined {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
            fault_epoch: failure
                .as_ref()
                .map(|failure| failure.fault_epoch)
                .unwrap_or(0),
            failure,
            quarantined_contexts: safety.quarantined_contexts,
            can_open_context: !quarantined,
            can_mutate_mappings: !quarantined,
            can_destroy_cleanly: !quarantined,
            counters: GpuFailureCounters {
                failures_observed: safety.failures,
                operations_retained: safety.operations_retained,
                resources_quarantined: safety.resources_quarantined,
            },
        }
    }

    /// Advise the OS to reclaim resident pages from this model's file-backed
    /// mappings.
    ///
    /// Linux uses `madvise(MADV_DONTNEED)` on exactly the mappings owned by
    /// this native model. Memory is not unmapped, tensor pointers remain
    /// valid, and later access refaults pages on demand. Other platforms
    /// return an explicit error (`ENOTSUP` from the native layer). The model
    /// must not be decoding while this is called; `Model`/`Context` are
    /// `!Send + !Sync`, so synchronous callers satisfy this by construction.
    pub fn release_mapping_pages(&mut self) -> std::result::Result<(), ResidencyError> {
        if !self.safety_observation().can_mutate_mappings {
            return Err(ResidencyError::Busy);
        }
        // SAFETY: raw is a live model; &mut self states exclusive use. The
        // native side takes its execution gate with try_to_lock and refuses
        // with EBUSY if any context has asynchronous compute in flight. It
        // iterates only this model's mappings and never unmaps or frees them,
        // so tensor pointers remain valid and later access refaults pages.
        let rc = unsafe { forge_sys::llama_model_release_pages(self.inner.raw) };
        if rc != 0 {
            return Err(ResidencyError::from_native_errno(rc));
        }
        Ok(())
    }

    /// Exact file-backed mapping metadata for every model tensor.
    ///
    /// Names and offsets come from the live native model. Anonymous tensors
    /// (for example repacked buffers) are reported with `file_backed == false`.
    /// The returned descriptors are owned values; no native pointer escapes.
    pub fn tensor_mappings(&self) -> Result<Vec<TensorMappingInfo>> {
        // SAFETY: raw is a live model; count is a pure getter.
        let count = unsafe { forge_sys::llama_model_tensor_mapping_count(self.inner.raw) };
        if count < 0 {
            return Err(Error::model("native tensor mapping count failed"));
        }
        let mut mappings = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_tensor_mapping {
                name: ptr::null(),
                file_backed: 0,
                mapping_index: -1,
                mapping_size: 0,
                offset: 0,
                size: 0,
                page_size: 0,
                page_start: 0,
                page_end: 0,
                mapping_id: 0,
                mapping_generation: 0,
                file_path: ptr::null(),
                file_size: 0,
            };
            // SAFETY: raw is a live model and out points to writable storage.
            let rc =
                unsafe { forge_sys::llama_model_tensor_mapping(self.inner.raw, index, &mut raw) };
            if rc != 0 {
                return Err(Error::model(format!(
                    "native tensor mapping lookup failed at index {index}"
                )));
            }
            if raw.name.is_null() {
                return Err(Error::model("native tensor mapping returned no name"));
            }
            // SAFETY: the name pointer is owned by the live model and valid
            // for the duration of this call; copy it immediately.
            let name = unsafe { CStr::from_ptr(raw.name) }
                .to_str()
                .map_err(|_| Error::model("tensor name is not UTF-8"))?
                .to_owned();
            let file_backed = raw.file_backed != 0;
            if file_backed && raw.mapping_index < 0 {
                return Err(Error::model("file-backed tensor has invalid mapping index"));
            }
            mappings.push(TensorMappingInfo {
                name,
                file_backed,
                mapping_index: file_backed.then_some(raw.mapping_index as u32),
                mapping_size: raw.mapping_size,
                offset: raw.offset,
                size: raw.size,
                page_size: raw.page_size,
                page_start: raw.page_start,
                page_end: raw.page_end,
                mapping_id: file_backed.then_some(raw.mapping_id),
                mapping_generation: file_backed.then_some(raw.mapping_generation),
                file_path: if raw.file_path.is_null() {
                    None
                } else {
                    Some(
                        unsafe { CStr::from_ptr(raw.file_path) }
                            .to_str()
                            .map_err(|_| Error::model("tensor mapping path is not UTF-8"))?
                            .to_owned(),
                    )
                },
                file_size: file_backed.then_some(raw.file_size),
            });
        }
        Ok(mappings)
    }

    /// Sample page residency for one named, file-backed tensor.
    ///
    /// The native layer validates the tensor name, mapping generation, mapping
    /// fragment, page bounds, and the per-call page budget. Linux uses
    /// `mincore()`; unsupported platforms return an explicit status. The
    /// sample is a point-in-time observation, not proof of a read or fault.
    pub fn sample_tensor_pages(&self, name: &str, max_pages: u64) -> Result<PageSample> {
        if max_pages == 0 {
            return Err(Error::invalid(
                "sample_tensor_pages requires max_pages greater than zero",
            ));
        }
        let name = CString::new(name).map_err(|_| Error::invalid("tensor name contains NUL"))?;
        let generation = self.lifetime_state()?.instance_id;
        let mut raw = forge_sys::llama_page_sample_result::default();
        // SAFETY: raw model is live; name is NUL-terminated; out is writable.
        let rc = unsafe {
            forge_sys::llama_model_sample_tensor_pages(
                self.inner.raw,
                name.as_ptr(),
                generation,
                max_pages,
                &mut raw,
            )
        };
        if rc != 0 {
            return Err(Error::model(format!(
                "native tensor page sampling failed with code {rc}"
            )));
        }
        let status = match raw.error {
            0 if raw.truncated != 0 || raw.unknown_pages > 0 => PageSampleStatus::Partial,
            0 => PageSampleStatus::Complete,
            95 => PageSampleStatus::Unsupported,
            116 => PageSampleStatus::Stale,
            2 => PageSampleStatus::Missing,
            22 => PageSampleStatus::Error,
            _ => PageSampleStatus::Unknown,
        };
        Ok(PageSample {
            requested_pages: raw.requested_pages,
            sampled_pages: raw.sampled_pages,
            unsampled_pages: raw.requested_pages.saturating_sub(raw.sampled_pages),
            skipped_pages: 0,
            budget_excluded_pages: 0,
            fresh_sampled_pages: raw.sampled_pages,
            reused_pages: 0,
            resident_pages: raw.resident_pages,
            nonresident_pages: raw.nonresident_pages,
            unknown_pages: raw.unknown_pages,
            failed_pages: raw.failed_pages,
            page_size: raw.page_size,
            max_pages: raw.max_pages,
            mapping_id: raw.mapping_id,
            mapping_generation: raw.mapping_generation,
            mapping_size: raw.mapping_size,
            sampled_at_sequence: 0,
            tensor_offset: raw.tensor_offset,
            tensor_size: raw.tensor_size,
            page_start: raw.page_start,
            page_end: raw.page_end,
            truncated: raw.truncated != 0,
            error: raw.error,
            status,
        })
    }

    /// Release pages for selected model tensor indices.
    ///
    /// The native side validates indices, maps them to exact model-owned
    /// mapping ranges, and conservatively skips pages shared with unselected
    /// file-backed tensors. It never unmaps or invalidates pointers. Callers
    /// must not call this during decode; `Model`/`Context` are
    /// `!Send + !Sync`, and this takes `&mut self`.
    pub fn release_tensor_pages(
        &mut self,
        indices: &[i32],
    ) -> std::result::Result<PageReleaseResult, ResidencyError> {
        if indices.is_empty() {
            return Err(ResidencyError::Invalid(
                "release_tensor_pages requires at least one tensor index".to_string(),
            ));
        }
        if !self.safety_observation().can_mutate_mappings {
            return Err(ResidencyError::Busy);
        }
        let mut out = forge_sys::llama_model_page_release_result::default();
        // SAFETY: raw is a live model; indices is a live slice; out is writable.
        let rc = unsafe {
            forge_sys::llama_model_release_tensor_pages(
                self.inner.raw,
                indices.as_ptr(),
                indices.len(),
                &mut out,
            )
        };
        if rc != 0 {
            return Err(ResidencyError::from_native_errno(rc));
        }
        Ok(PageReleaseResult {
            released_bytes: out.released_bytes,
            skipped_shared_bytes: out.skipped_shared_bytes,
            non_file_backed_tensors: out.non_file_backed_tensors,
            selected_tensors: out.selected_tensors,
        })
    }

    /// Best-effort `MADV_WILLNEED` for selected tensor pages.
    ///
    /// Returns page bytes submitted to the native advice call. This is a hint,
    /// not a synchronous read or a residency guarantee; unsupported platforms
    /// return an explicit error.
    pub fn prefetch_tensor_pages(&mut self, indices: &[i32]) -> Result<u64> {
        if indices.is_empty() {
            return Err(Error::invalid(
                "prefetch_tensor_pages requires at least one tensor index",
            ));
        }
        if !self.safety_observation().can_mutate_mappings {
            return Err(Error::context(
                "model is quarantined; prefetch refused until process restart",
            ));
        }
        let mut requested = 0u64;
        // SAFETY: raw is a live model; indices is a live slice; requested is
        // writable. The native side only advises validated model mappings.
        let rc = unsafe {
            forge_sys::llama_model_prefetch_tensor_pages(
                self.inner.raw,
                indices.as_ptr(),
                indices.len(),
                &mut requested,
            )
        };
        if rc != 0 {
            return Err(Error::model(format!(
                "native tensor page prefetch failed with errno {rc}; ENOTSUP (95) indicates an unsupported platform"
            )));
        }
        Ok(requested)
    }

    /// Training context length the model was built with.
    pub fn n_ctx_train(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_ctx_train(self.inner.raw) };
        u32_from_upstream("n_ctx_train", n)
    }

    /// Embedding width.
    pub fn n_embd(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_embd(self.inner.raw) };
        u32_from_upstream("n_embd", n)
    }

    /// Input embedding width: one row of floats per token in an
    /// embedding batch (see [`BatchBuilder`](crate::batch::BatchBuilder)).
    pub fn n_embd_inp(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_embd_inp(self.inner.raw) };
        u32_from_upstream("n_embd_inp", n)
    }

    /// Output embedding width: one row of floats per
    /// [`Embeddings`](crate::context::Embeddings) output.
    pub fn n_embd_out(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_embd_out(self.inner.raw) };
        u32_from_upstream("n_embd_out", n)
    }

    /// Classifier head width: floats per sequence under RANK pooling.
    pub fn n_cls_out(&self) -> u32 {
        // SAFETY: raw is a live model; pure infallible getter.
        unsafe { forge_sys::llama_model_n_cls_out(self.inner.raw) }
    }

    /// Whether the model has an encoder (used to resolve the effective
    /// causal-attention state, which upstream exposes no getter for).
    pub fn has_encoder(&self) -> bool {
        // SAFETY: raw is a live model; pure predicate.
        unsafe { forge_sys::llama_model_has_encoder(self.inner.raw) }
    }

    /// Number of transformer layers.
    pub fn n_layer(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_layer(self.inner.raw) };
        u32_from_upstream("n_layer", n)
    }

    /// Number of transformer layers plus the output layer that the native
    /// loader assigned to a non-CPU device.
    ///
    /// This is model-load placement readback, not proof that a device was
    /// initialized, that inference ran there, or that the allocation is
    /// resident. CPU-only loads return zero.
    pub fn effective_gpu_layers(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let count = unsafe { forge_sys::llama_model_effective_gpu_layers(self.inner.raw) };
        u32_from_upstream("effective_gpu_layers", count)
    }

    /// Native device type assigned to transformer layer `il` after load.
    pub fn layer_device_type(&self, il: u32) -> Result<crate::device::DeviceType> {
        let il = i32::try_from(il).map_err(|_| Error::invalid("layer index exceeds i32::MAX"))?;
        // SAFETY: raw is a live model; the native side bounds-checks `il`.
        let kind = unsafe { forge_sys::llama_model_layer_device_type(self.inner.raw, il) };
        if kind < 0 {
            return Err(Error::invalid(format!("layer index {il} is out of range")));
        }
        Ok(crate::device::DeviceType::from_ggml(kind))
    }

    /// Native device type assigned to the output layer after load.
    pub fn output_device_type(&self) -> Result<crate::device::DeviceType> {
        // SAFETY: raw is a live model; pure getter.
        let kind = unsafe { forge_sys::llama_model_output_device_type(self.inner.raw) };
        if kind < 0 {
            return Err(Error::model("native output device is unavailable"));
        }
        Ok(crate::device::DeviceType::from_ggml(kind))
    }

    /// Native model-only allocation breakdown grouped by backend buffer
    /// type. Context and compute fields are zero; use
    /// [`Context::memory_breakdown`](crate::Context::memory_breakdown) once a
    /// context exists.
    pub fn memory_breakdown(&self) -> Result<Vec<crate::context::BufferMemory>> {
        // SAFETY: raw is a live model; pure snapshot.
        let count = unsafe { forge_sys::llama_model_memory_breakdown_count(self.inner.raw) };
        if count < 0 {
            return Err(Error::model("native model memory breakdown count failed"));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_buffer_memory_info::default();
            // SAFETY: index is in range and raw is writable.
            let rc = unsafe {
                forge_sys::llama_model_memory_breakdown_entry(self.inner.raw, index, &mut raw)
            };
            if rc != 0 {
                return Err(Error::model(format!(
                    "native model memory breakdown entry {index} failed"
                )));
            }
            entries.push(crate::context::BufferMemory {
                // SAFETY: the bridge NUL-terminates both fixed arrays.
                buffer_type: unsafe { CStr::from_ptr(raw.buffer_type.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                // SAFETY: same as above.
                device_name: unsafe { CStr::from_ptr(raw.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                model_bytes: u64::try_from(raw.model_bytes).unwrap_or(u64::MAX),
                context_bytes: u64::try_from(raw.context_bytes).unwrap_or(u64::MAX),
                compute_bytes: u64::try_from(raw.compute_bytes).unwrap_or(u64::MAX),
            });
        }
        Ok(entries)
    }

    /// Read-only tensor-to-buffer ownership metadata for every model tensor.
    pub fn tensor_storage(&self) -> Result<Vec<TensorStorageInfo>> {
        // SAFETY: raw is a live model; pure snapshot.
        let count = unsafe { forge_sys::llama_model_tensor_storage_count(self.inner.raw) };
        if count < 0 {
            return Err(Error::model("native tensor storage count failed"));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_tensor_storage_info::default();
            // SAFETY: index is in range and raw is writable.
            let rc = unsafe {
                forge_sys::llama_model_tensor_storage_entry(self.inner.raw, index, &mut raw)
            };
            if rc != 0 {
                return Err(Error::model(format!(
                    "native tensor storage entry {index} failed"
                )));
            }
            entries.push(TensorStorageInfo {
                // SAFETY: the native bridge NUL-terminates all fixed arrays.
                name: unsafe { CStr::from_ptr(raw.name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                buffer_type: unsafe { CStr::from_ptr(raw.buffer_type.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                device_name: unsafe { CStr::from_ptr(raw.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                type_name: unsafe { CStr::from_ptr(raw.type_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                layer: u32::try_from(raw.layer).ok(),
                buffer_index: u32::try_from(raw.buffer_index).unwrap_or(u32::MAX),
                is_host: raw.is_host != 0,
                file_backed: raw.file_backed != 0,
                tensor_bytes: raw.tensor_bytes,
                tensor_offset: (raw.tensor_offset != u64::MAX).then_some(raw.tensor_offset),
                buffer_bytes: raw.buffer_bytes,
            });
        }
        Ok(entries)
    }

    /// Read a bounded byte range from one named model tensor. The model must be
    /// quiescent; this is a read-only copy and never mutates tensor storage.
    pub fn read_tensor_bytes(&self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let name = CString::new(name)
            .map_err(|_| Error::invalid("tensor name contains an interior NUL"))?;
        // SAFETY: raw is a live model; name and out are valid for this call;
        // the native side validates the tensor name and byte range.
        let rc = unsafe {
            forge_sys::llama_model_tensor_get_bytes(
                self.inner.raw,
                name.as_ptr(),
                offset,
                out.as_mut_ptr().cast(),
                out.len(),
            )
        };
        if rc != 0 {
            return Err(Error::model(format!(
                "tensor byte read failed for '{name:?}' at offset {offset} ({} bytes)",
                out.len()
            )));
        }
        Ok(())
    }

    /// Read-only MoE expert metadata and binding generation for this model.
    pub fn expert_info(&self) -> Result<ModelExpertInfo> {
        let mut raw = forge_sys::llama_model_expert_info::default();
        // SAFETY: raw is a live model; out points to writable storage.
        let rc = unsafe { forge_sys::llama_model_expert_info(self.inner.raw, &mut raw) };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("model expert info", rc));
        }
        let info = parse_model_expert_info(&raw);
        debug_assert_eq!(info.observer_contract_version, EXPERT_CONTRACT_VERSION);
        Ok(info)
    }

    /// Read-only routed/shared expert tensor descriptors with native layout
    /// facts and host-slab bindability.
    pub fn expert_tensors(&self) -> Result<Vec<ExpertTensorInfo>> {
        // SAFETY: raw is a live model; pure count query.
        let count = unsafe { forge_sys::llama_model_expert_tensor_count(self.inner.raw) };
        if count < 0 {
            return Err(Error::model(format!(
                "native expert tensor count failed ({count})"
            )));
        }
        let mut tensors = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_model_tensor_expert_desc::default();
            // SAFETY: index is in range and raw is writable.
            let rc = unsafe {
                forge_sys::llama_model_expert_tensor_desc(self.inner.raw, index, &mut raw)
            };
            if rc != forge_sys::expert::OK {
                return Err(Error::model(format!(
                    "native expert tensor descriptor {index} failed ({rc})"
                )));
            }
            tensors.push(parse_tensor_expert_desc(&raw));
        }
        Ok(tensors)
    }

    /// Read-only tensor inventory for one `blk.N` layer.
    pub fn layer_staging_plan(&self, layer: u32) -> Result<LayerStagingPlan> {
        let tensors: Vec<TensorStorageInfo> = self
            .tensor_storage()?
            .into_iter()
            .filter(|tensor| tensor.layer == Some(layer))
            .collect();
        if tensors.is_empty() {
            return Err(Error::invalid(format!(
                "layer {layer} has no model tensors"
            )));
        }
        let total_bytes = tensors
            .iter()
            .try_fold(0u64, |total, tensor| total.checked_add(tensor.tensor_bytes))
            .ok_or_else(|| Error::model("layer tensor byte total overflow"))?;
        Ok(LayerStagingPlan {
            layer,
            tensors,
            total_bytes,
        })
    }

    /// Number of attention heads.
    pub fn n_head(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_head(self.inner.raw) };
        u32_from_upstream("n_head", n)
    }

    /// Number of key/value attention heads.
    pub fn n_head_kv(&self) -> Result<u32> {
        // SAFETY: raw is a live model; pure getter.
        let n = unsafe { forge_sys::llama_model_n_head_kv(self.inner.raw) };
        u32_from_upstream("n_head_kv", n)
    }

    pub(crate) fn raw(&self) -> *mut forge_sys::llama_model {
        self.inner.raw
    }

    pub(crate) fn inner(&self) -> &Rc<ModelInner> {
        &self.inner
    }
}

/// Convert a non-negative upstream `int32` dimension, rejecting negatives.
pub(crate) fn u32_from_upstream(name: &str, value: c_int) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::model(format!("{name} is negative: {value}")))
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("n_params", &self.n_params())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_prompt_ids_are_stable() {
        assert_eq!(QWEN25_DIAGNOSTIC_PROMPT, "hi, what's 2+2=?");
        assert_eq!(QWEN25_DIAGNOSTIC_PROMPT_IDS.len(), 9);
    }

    #[test]
    fn model_options_default_is_cpu_plain() {
        let options = ModelOptions::default();
        assert!(!options.check_tensors);
        assert_eq!(options.gpu_layers, GpuLayers::Cpu);
        // Native defaults (verified against the pinned headers), *not*
        // zero: defaults must pass upstream exactly what plain loads
        // always have.
        assert_eq!(options.split_mode, SplitMode::Layer);
        assert_eq!(options.load_mode, ModelLoadMode::Auto);
        assert_eq!(options.main_gpu, 0);
        assert!(options.tensor_split.is_none());
        assert!(options.devices.is_none());
        assert_eq!(options.use_extra_bufts, None);
    }

    #[test]
    fn repacking_can_be_disabled_without_changing_the_default() {
        let options = ModelOptions::default();
        assert_eq!(options.use_extra_bufts, None);
        assert_eq!(
            options.without_cpu_weight_repacking().use_extra_bufts,
            Some(false)
        );
    }

    #[test]
    fn gpu_layers_map_to_native() {
        assert_eq!(GpuLayers::Cpu.as_native().unwrap(), 0);
        assert_eq!(GpuLayers::All.as_native().unwrap(), -1);
        assert_eq!(GpuLayers::Count(0).as_native().unwrap(), 0);
        assert_eq!(GpuLayers::Count(12).as_native().unwrap(), 12);
        assert!(GpuLayers::Count(u32::MAX).as_native().is_err());
    }

    #[test]
    fn split_mode_maps_to_native() {
        assert_eq!(SplitMode::None.as_native(), 0);
        assert_eq!(SplitMode::Layer.as_native(), 1);
        assert_eq!(SplitMode::Row.as_native(), 2);
        assert_eq!(SplitMode::Tensor.as_native(), 3);
    }

    #[test]
    fn load_mode_maps_to_native() {
        assert_eq!(ModelLoadMode::Auto.as_native(), -1);
        assert_eq!(ModelLoadMode::NoMmap.as_native(), 0);
        assert_eq!(ModelLoadMode::Mmap.as_native(), 1);
        assert_eq!(ModelLoadMode::Mlock.as_native(), 2);
        assert_eq!(ModelLoadMode::MmapMlock.as_native(), 3);
        assert_eq!(ModelLoadMode::MmapNoPrefetch.as_native(), 5);
    }

    #[test]
    fn no_prefetch_is_opt_in() {
        assert_eq!(ModelOptions::default().load_mode, ModelLoadMode::Auto);
        let options = ModelOptions {
            load_mode: ModelLoadMode::MmapNoPrefetch,
            ..ModelOptions::default()
        };
        assert_eq!(options.load_mode.as_native(), 5);
    }

    #[test]
    fn host_resident_tensor_patterns_are_validated_and_opt_in() {
        assert!(ModelOptions::default()
            .host_resident_tensor_patterns
            .is_empty());
        let options = ModelOptions::default()
            .with_host_resident_tensor_patterns(["^blk\\.37\\.ffn_.*_exps\\.weight$"]);
        assert_eq!(options.host_resident_tensor_patterns.len(), 1);
        assert!(
            validate_host_resident_tensor_patterns(&options.host_resident_tensor_patterns).is_ok()
        );
        assert!(validate_host_resident_tensor_patterns(&["".to_string()]).is_err());
        assert!(validate_host_resident_tensor_patterns(&["bad\0pattern".to_string()]).is_err());
        assert!(validate_host_resident_tensor_patterns(&vec!["x".to_string(); 4097]).is_err());
    }

    #[test]
    fn tensor_split_values_are_validated() {
        assert!(validate_tensor_split_values(&[]).is_err());
        assert!(validate_tensor_split_values(&[0.5, 0.5]).is_ok());
        assert!(validate_tensor_split_values(&[0.0, 0.0]).is_ok());
        assert!(validate_tensor_split_values(&[-1.0]).is_err());
        assert!(validate_tensor_split_values(&[f32::NAN]).is_err());
        assert!(validate_tensor_split_values(&[f32::INFINITY]).is_err());
    }

    #[test]
    fn gpu_expert_streaming_owner_is_single_owner_and_releasable() {
        let owner = GpuExpertStreamingOwner::default();
        assert!(owner.acquire(11).is_ok());
        assert!(owner.acquire(11).is_ok());
        let error = owner
            .acquire(22)
            .expect_err("second context must not own model-level GPU expert streaming");
        assert!(matches!(error, crate::gpu::GpuError::Busy(_)), "{error:?}");
        assert!(error.to_string().contains("context 11"));
        owner.release(22);
        assert!(matches!(
            owner.acquire(22),
            Err(crate::gpu::GpuError::Busy(_))
        ));
        owner.release(11);
        assert!(owner.acquire(22).is_ok());
    }
}
