//! Owner-thread retirement for pending ggml-backed GPU operation handles.
//!
//! `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` own
//! `Rc`-backed ggml tensors, streaming leases and completion fences. They are
//! `!Send`/`!Sync` and their native owners must be polled and destroyed on the
//! thread that owns the ggml backend, because ggml buffers/contexts and the
//! `Rc`/`RefCell` retention graphs are not synchronized for cross-thread
//! access or destruction. Moving those handles to a background thread would
//! either be impossible in safe Rust or require an unsound `unsafe impl Send`.
//!
//! [`GpuOwnerRetirementQueue`] lets the owner thread stop waiting on a pending
//! handle without moving the handle across threads. Retirement performs one
//! non-blocking completion poll; a still-pending handle remains owned by the
//! queue, and a later [`GpuOwnerRetirementQueue::drain`] call on the same owner
//! thread polls it again and releases/destroys it only after completion (or
//! existing fail-closed failure disposition) is proven. No native resource is
//! destroyed from a background or invalid thread.
//!
//! `GpuTransfer` and `GpuExpertTransferJob` are provider-scheduled handles
//! that do not own ggml tensor/lease graphs; their existing background
//! abandonment remains unchanged. In-flight CUDA work still cannot be
//! interrupted, and the queue does not claim that it can.
//!
//! `GpuDenseStreaming`, `GpuExpertStreaming` and `GpuPagedKv` attach a
//! session retirement association to handles they create. Retiring such a
//! handle through any queue updates that session's
//! [`GpuSessionRetirementObservation`]; the session can therefore refuse
//! shutdown (`try_shutdown`/`shutdown`) while associated handles remain pending
//! owner-thread drain or failed closed, without the session taking ownership
//! of the queue or touching non-`Send` handles itself.
//!
//! # Owner-thread example
//!
//! ```ignore
//! let mut retirement = GpuOwnerRetirementQueue::new();
//! let tensor = streaming.matmul_bound_async(resource_id, generation, &activation)?;
//! match retirement.retire_async_tensor(tensor)? {
//!     GpuOwnerRetirementOutcome::PendingOwnerThreadDrain => {}
//!     GpuOwnerRetirementOutcome::CompletedAndReleased => {}
//!     other => { /* failed/rolled back */ }
//! }
//! // ... continue owner-thread work ...
//! let observation = retirement.drain()?;
//! ```
//!
//! The queue itself is `!Send`; the following example must not compile:
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<forge_core::GpuOwnerRetirementQueue>();
//! ```

use std::cell::{Cell, RefCell};
use std::fmt;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::thread::{self, ThreadId};

use crate::gpu::async_exec::{GpuAsyncOperation, GpuAsyncState, GpuAsyncTensor};
use crate::gpu::paged_kv::{GpuPagedKvCopyOperation, GpuPagedKvCopyState};
use crate::gpu::safety::GpuOperationSafetyState;
use crate::gpu::GpuError;

/// Version of the additive owner-thread retirement contract.
pub const GPU_OWNER_RETIREMENT_CONTRACT_VERSION: u32 = 1;

/// Version of the additive session retirement-coordination contract.
pub const GPU_SESSION_RETIREMENT_CONTRACT_VERSION: u32 = 1;

/// Outcome of one owner-thread retirement request or drain transition.
///
/// `PendingOwnerThreadDrain` means the handle is still retained by the queue
/// and has not been destroyed. Completion remains non-interruptible native
/// work; callers must drain on the owner thread to retire it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuOwnerRetirementOutcome {
    /// The handle is still pending; ownership is retained by the queue until a
    /// later owner-thread drain observes completion/failure.
    PendingOwnerThreadDrain,
    /// Completion was proven and the handle plus its retentions were released
    /// on the owner thread.
    CompletedAndReleased,
    /// A transactional failure was proven rolled back and its retentions were
    /// released on the owner thread.
    FailedRolledBackAndReleased,
    /// Failure/quarantine was proven and the handle was disposed fail-closed on
    /// the owner thread; its retained resources remain quarantined until
    /// process exit and the process safety latch remains set.
    FailedRetained,
}

impl GpuOwnerRetirementOutcome {
    /// True when the queue still owns the pending handle.
    pub const fn is_pending(self) -> bool {
        matches!(self, Self::PendingOwnerThreadDrain)
    }

    /// True when the queue no longer owns the handle.
    pub const fn is_terminal(self) -> bool {
        !self.is_pending()
    }
}

/// Snapshot of one owner-thread retirement queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuOwnerRetirementObservation {
    pub contract_version: u32,
    /// Handles still retained while native completion/failure is pending.
    pub pending: u32,
    /// Handles whose completion was proven and released.
    pub completed_and_released: u64,
    /// Handles whose transactional failure was proven rolled back and released.
    pub failed_rolled_back_and_released: u64,
    /// Handles disposed fail-closed after failure/quarantine was proven.
    pub failed_retained: u64,
    /// Total terminal handles retired by this queue.
    pub total_retired: u64,
}

/// Snapshot of retired handles associated with one GPU streaming session.
///
/// Handles created by `GpuDenseStreaming`, `GpuExpertStreaming` and
/// `GpuPagedKv` carry an association to that session. Retiring such a handle
/// through any [`GpuOwnerRetirementQueue`] updates the association, so the
/// session can report pending and terminal retirement state and refuse
/// shutdown until pending work has been drained on its owner thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuSessionRetirementObservation {
    pub contract_version: u32,
    /// Associated handles still retained by retirement queues while completion
    /// or failure remains unproven.
    pub pending: u32,
    /// Associated handles whose completion was proven and released.
    pub completed_and_released: u64,
    /// Associated handles whose transactional failure was proven rolled back
    /// and released.
    pub failed_rolled_back_and_released: u64,
    /// Associated handles disposed fail-closed after failure/quarantine.
    pub failed_retained: u64,
    /// Total terminal associated handles observed by this session.
    pub total_retired: u64,
}

impl GpuSessionRetirementObservation {
    /// True when no associated retired handle is pending and no associated
    /// retired handle failed closed. Session health/quarantine still applies
    /// independently to shutdown.
    pub const fn is_clear(&self) -> bool {
        self.pending == 0 && self.failed_retained == 0
    }
}

#[derive(Default)]
struct SessionRetirementTracker {
    pending: u32,
    completed_and_released: u64,
    failed_rolled_back_and_released: u64,
    failed_retained: u64,
}

impl SessionRetirementTracker {
    fn observation(&self) -> GpuSessionRetirementObservation {
        GpuSessionRetirementObservation {
            contract_version: GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
            pending: self.pending,
            completed_and_released: self.completed_and_released,
            failed_rolled_back_and_released: self.failed_rolled_back_and_released,
            failed_retained: self.failed_retained,
            total_retired: self
                .completed_and_released
                .saturating_add(self.failed_rolled_back_and_released)
                .saturating_add(self.failed_retained),
        }
    }
}

/// Owner-thread session retirement coordinator held by a streaming session and
/// referenced by handles it creates.
pub(crate) struct GpuSessionRetirement {
    owner_thread: ThreadId,
    tracker: Rc<RefCell<SessionRetirementTracker>>,
}

impl GpuSessionRetirement {
    pub(crate) fn new() -> Self {
        Self {
            owner_thread: thread::current().id(),
            tracker: Rc::new(RefCell::new(SessionRetirementTracker::default())),
        }
    }

    pub(crate) fn association(&self) -> GpuRetirementAssociation {
        GpuRetirementAssociation {
            owner_thread: self.owner_thread,
            tracker: Rc::clone(&self.tracker),
            counted_pending: Rc::new(Cell::new(false)),
        }
    }

    pub(crate) fn ensure_owner_thread(&self) -> Result<(), GpuError> {
        if thread::current().id() == self.owner_thread {
            Ok(())
        } else {
            Err(GpuError::InvalidState(
                "GPU session retirement state must be accessed on the owner thread that opened the session"
                    .to_string(),
            ))
        }
    }

    pub(crate) fn observation_unchecked(&self) -> GpuSessionRetirementObservation {
        self.tracker.borrow().observation()
    }

    pub(crate) fn observation(&self) -> Result<GpuSessionRetirementObservation, GpuError> {
        self.ensure_owner_thread()?;
        Ok(self.observation_unchecked())
    }

    /// Gate session shutdown on the associated retirement state.
    pub(crate) fn check_shutdown_gate(&self) -> Result<GpuSessionRetirementObservation, GpuError> {
        let observation = self.observation()?;
        if observation.pending != 0 {
            return Err(GpuError::Busy(format!(
                "{} retired GPU handles associated with this session are still pending owner-thread drain",
                observation.pending
            )));
        }
        if observation.failed_retained != 0 {
            return Err(GpuError::DeviceUnavailable(format!(
                "{} retired GPU handles associated with this session failed and were retained fail-closed; process restart required",
                observation.failed_retained
            )));
        }
        Ok(observation)
    }
}

/// Shared cloneable association from a session-created handle back to the
/// session retirement tracker. It never owns native resources itself.
#[derive(Clone)]
pub(crate) struct GpuRetirementAssociation {
    owner_thread: ThreadId,
    tracker: Rc<RefCell<SessionRetirementTracker>>,
    counted_pending: Rc<Cell<bool>>,
}

impl GpuRetirementAssociation {
    fn owner_thread(&self) -> ThreadId {
        self.owner_thread
    }

    fn register_pending(&self) {
        if !self.counted_pending.replace(true) {
            let mut tracker = self.tracker.borrow_mut();
            tracker.pending = tracker.pending.saturating_add(1);
        }
    }

    fn record_terminal(&self, poll: RetirementPoll) {
        let was_pending = self.counted_pending.replace(false);
        let mut tracker = self.tracker.borrow_mut();
        if was_pending {
            tracker.pending = tracker.pending.saturating_sub(1);
        }
        match poll {
            RetirementPoll::Completed => {
                tracker.completed_and_released = tracker.completed_and_released.saturating_add(1);
            }
            RetirementPoll::FailedRolledBack => {
                tracker.failed_rolled_back_and_released =
                    tracker.failed_rolled_back_and_released.saturating_add(1);
            }
            RetirementPoll::FailedRetained => {
                tracker.failed_retained = tracker.failed_retained.saturating_add(1);
            }
            RetirementPoll::Pending => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetirementPoll {
    Pending,
    Completed,
    FailedRolledBack,
    FailedRetained,
}

fn classify_safety(state: GpuOperationSafetyState) -> RetirementPoll {
    match state {
        GpuOperationSafetyState::InFlight => RetirementPoll::Pending,
        GpuOperationSafetyState::Completed => RetirementPoll::Completed,
        GpuOperationSafetyState::FailedRolledBack => RetirementPoll::FailedRolledBack,
        GpuOperationSafetyState::FailedRetained => RetirementPoll::FailedRetained,
    }
}

#[cfg(test)]
pub(crate) struct SyntheticRetirable {
    pub(crate) poll: Box<dyn FnMut() -> GpuOwnerRetirementOutcome>,
    pub(crate) fail_closed: bool,
    pub(crate) on_drop: Option<Box<dyn FnOnce(bool)>>,
    pub(crate) association: Option<GpuRetirementAssociation>,
}

#[cfg(test)]
impl Drop for SyntheticRetirable {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop(self.fail_closed);
        }
    }
}

enum RetirableWork {
    AsyncOperation(Box<GpuAsyncOperation>),
    AsyncTensor(Box<GpuAsyncTensor>),
    PagedKvCopy(Box<GpuPagedKvCopyOperation>),
    #[cfg(test)]
    Synthetic(Box<SyntheticRetirable>),
}

impl RetirableWork {
    fn poll(&mut self) -> RetirementPoll {
        match self {
            Self::AsyncOperation(operation) => {
                if operation.state() == GpuAsyncState::Pending {
                    let _ = operation.query();
                }
                classify_safety(operation.safety().state)
            }
            Self::AsyncTensor(tensor) => {
                if tensor.operation().state() == GpuAsyncState::Pending {
                    let _ = tensor.query();
                }
                classify_safety(tensor.safety().state)
            }
            Self::PagedKvCopy(operation) => {
                if operation.state() == GpuPagedKvCopyState::Pending {
                    let _ = operation.query();
                }
                classify_safety(operation.safety().state)
            }
            #[cfg(test)]
            Self::Synthetic(synthetic) => match (synthetic.poll)() {
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain => RetirementPoll::Pending,
                GpuOwnerRetirementOutcome::CompletedAndReleased => RetirementPoll::Completed,
                GpuOwnerRetirementOutcome::FailedRolledBackAndReleased => {
                    RetirementPoll::FailedRolledBack
                }
                GpuOwnerRetirementOutcome::FailedRetained => RetirementPoll::FailedRetained,
            },
        }
    }
}

impl RetirableWork {
    fn association_owner_thread(&self) -> Option<ThreadId> {
        match self {
            Self::AsyncOperation(operation) => operation
                .retirement_association()
                .map(GpuRetirementAssociation::owner_thread),
            Self::AsyncTensor(tensor) => tensor
                .operation()
                .retirement_association()
                .map(GpuRetirementAssociation::owner_thread),
            Self::PagedKvCopy(operation) => operation
                .retirement_association()
                .map(GpuRetirementAssociation::owner_thread),
            #[cfg(test)]
            Self::Synthetic(synthetic) => synthetic
                .association
                .as_ref()
                .map(GpuRetirementAssociation::owner_thread),
        }
    }

    fn association(&self) -> Option<GpuRetirementAssociation> {
        match self {
            Self::AsyncOperation(operation) => operation.retirement_association().cloned(),
            Self::AsyncTensor(tensor) => tensor.operation().retirement_association().cloned(),
            Self::PagedKvCopy(operation) => operation.retirement_association().cloned(),
            #[cfg(test)]
            Self::Synthetic(synthetic) => synthetic.association.clone(),
        }
    }

    /// Blocking finalization used only by owner-thread queue `Drop` after the
    /// normal non-blocking drain still sees pending work. Returns the terminal
    /// classification so the session association can be updated accurately.
    fn finish_blocking(self) -> RetirementPoll {
        match self {
            Self::AsyncOperation(operation) => {
                let mut operation = *operation;
                let terminal = loop {
                    match operation.wait() {
                        Ok(GpuAsyncState::Completed) => break RetirementPoll::Completed,
                        Ok(GpuAsyncState::Failed) | Err(_) => break RetirementPoll::FailedRetained,
                        Ok(GpuAsyncState::Pending) => continue,
                    }
                };
                drop(operation);
                terminal
            }
            Self::AsyncTensor(tensor) => {
                let tensor = *tensor;
                match tensor.wait() {
                    Ok(output) => {
                        drop(output);
                        RetirementPoll::Completed
                    }
                    Err(_) => RetirementPoll::FailedRetained,
                }
            }
            Self::PagedKvCopy(operation) => {
                let mut operation = *operation;
                let terminal = loop {
                    match operation.wait() {
                        Ok(GpuPagedKvCopyState::Completed) => {
                            break RetirementPoll::Completed;
                        }
                        Ok(GpuPagedKvCopyState::Pending) => continue,
                        Ok(GpuPagedKvCopyState::Failed) | Err(_) => {
                            break match classify_safety(operation.safety().state) {
                                RetirementPoll::FailedRolledBack => {
                                    RetirementPoll::FailedRolledBack
                                }
                                RetirementPoll::Completed => RetirementPoll::Completed,
                                _ => RetirementPoll::FailedRetained,
                            };
                        }
                    }
                };
                drop(operation);
                terminal
            }
            #[cfg(test)]
            Self::Synthetic(synthetic) => {
                let terminal = if synthetic.fail_closed {
                    RetirementPoll::FailedRetained
                } else {
                    RetirementPoll::Completed
                };
                drop(synthetic);
                terminal
            }
        }
    }
}

/// Owner-thread queue for pending non-`Send` ggml-backed GPU handles.
///
/// The queue is bound to the thread that creates it and is itself `!Send` and
/// `!Sync`. Every method that touches retained handles rejects a foreign
/// thread before polling or dropping anything (fail-closed). The queue keeps
/// pending handles alive, including their completion fences, leases, tensors
/// and backing memory, until a later owner-thread [`Self::drain`] observes
/// completion or failure.
///
/// Dropping the queue itself first drains on the owner thread and then drops
/// any still-pending handles through their existing owner-thread `Drop`
/// implementations (blocking completion wait or fail-closed retention). If a
/// queue were somehow dropped on a foreign thread, its retained handles are
/// intentionally leaked rather than destroyed on the wrong thread. Call
/// [`Self::try_shutdown`] to verify that no retired work remains pending
/// before tearing the queue down.
pub struct GpuOwnerRetirementQueue {
    owner_thread: ThreadId,
    // ManuallyDrop so a wrong-thread Drop can fail closed without running
    // native/tensor destructors on the wrong thread.
    pending: ManuallyDrop<Vec<RetirableWork>>,
    completed_and_released: u64,
    failed_rolled_back_and_released: u64,
    failed_retained: u64,
    // Preserve !Send/!Sync even if retained handle types change.
    _not_send_or_sync: PhantomData<Rc<RefCell<()>>>,
}

impl fmt::Debug for GpuOwnerRetirementQueue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuOwnerRetirementQueue")
            .field("owner_thread_is_current", &self.owner_thread_is_current())
            .field("pending", &self.pending.len())
            .field("completed_and_released", &self.completed_and_released)
            .field(
                "failed_rolled_back_and_released",
                &self.failed_rolled_back_and_released,
            )
            .field("failed_retained", &self.failed_retained)
            .finish()
    }
}

impl Default for GpuOwnerRetirementQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuOwnerRetirementQueue {
    /// Create an empty queue bound to the calling thread.
    pub fn new() -> Self {
        Self {
            owner_thread: thread::current().id(),
            pending: ManuallyDrop::new(Vec::new()),
            completed_and_released: 0,
            failed_rolled_back_and_released: 0,
            failed_retained: 0,
            _not_send_or_sync: PhantomData,
        }
    }

    /// True when called on the thread that created this queue.
    pub fn owner_thread_is_current(&self) -> bool {
        thread::current().id() == self.owner_thread
    }

    fn ensure_owner_thread(&self) -> Result<(), GpuError> {
        if self.owner_thread_is_current() {
            Ok(())
        } else {
            Err(GpuError::InvalidState(
                "owner-thread retirement queue must be used on the thread that created it"
                    .to_string(),
            ))
        }
    }

    fn record_terminal(&mut self, poll: RetirementPoll) {
        match poll {
            RetirementPoll::Completed => {
                self.completed_and_released = self.completed_and_released.saturating_add(1);
            }
            RetirementPoll::FailedRolledBack => {
                self.failed_rolled_back_and_released =
                    self.failed_rolled_back_and_released.saturating_add(1);
            }
            RetirementPoll::FailedRetained => {
                self.failed_retained = self.failed_retained.saturating_add(1);
            }
            RetirementPoll::Pending => {}
        }
    }

    fn outcome_for_poll(poll: RetirementPoll) -> GpuOwnerRetirementOutcome {
        match poll {
            RetirementPoll::Pending => GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            RetirementPoll::Completed => GpuOwnerRetirementOutcome::CompletedAndReleased,
            RetirementPoll::FailedRolledBack => {
                GpuOwnerRetirementOutcome::FailedRolledBackAndReleased
            }
            RetirementPoll::FailedRetained => GpuOwnerRetirementOutcome::FailedRetained,
        }
    }

    fn retire_work(
        &mut self,
        mut work: RetirableWork,
    ) -> Result<GpuOwnerRetirementOutcome, GpuError> {
        if !self.owner_thread_is_current() {
            // Never poll or run destructors for non-Send handles off the owner
            // thread; leak fail-closed if a foreign-thread call is somehow made.
            std::mem::forget(work);
            return Err(GpuError::InvalidState(
                "owner-thread retirement queue must be used on the thread that created it"
                    .to_string(),
            ));
        }
        if let Some(association_thread) = work.association_owner_thread() {
            if association_thread != self.owner_thread {
                // A handle associated with a session on another owner thread
                // must never be retired here; leak fail-closed instead.
                std::mem::forget(work);
                return Err(GpuError::InvalidState(
                    "retired handle is associated with a session on a different owner thread"
                        .to_string(),
                ));
            }
        }
        let poll = work.poll();
        let association = work.association();
        match poll {
            RetirementPoll::Pending => {
                if let Some(association) = &association {
                    association.register_pending();
                }
                self.pending.push(work);
            }
            terminal => {
                drop(work);
                if let Some(association) = association {
                    association.record_terminal(terminal);
                }
                self.record_terminal(terminal);
            }
        }
        Ok(Self::outcome_for_poll(poll))
    }

    /// Retire a generic ggml-backed asynchronous operation handle.
    ///
    /// Performs one non-blocking completion poll. On completion/failure the
    /// handle is disposed on the calling owner thread; while pending it is
    /// retained by the queue and the call returns immediately.
    pub fn retire_async_operation(
        &mut self,
        operation: GpuAsyncOperation,
    ) -> Result<GpuOwnerRetirementOutcome, GpuError> {
        self.retire_work(RetirableWork::AsyncOperation(Box::new(operation)))
    }

    /// Retire an asynchronous operation paired with its output tensor.
    ///
    /// Performs one non-blocking completion poll. The output tensor remains
    /// retained until completion is proven; pending work is retained by the
    /// queue and released on a later owner-thread drain.
    pub fn retire_async_tensor(
        &mut self,
        tensor: GpuAsyncTensor,
    ) -> Result<GpuOwnerRetirementOutcome, GpuError> {
        self.retire_work(RetirableWork::AsyncTensor(Box::new(tensor)))
    }

    /// Retire a transactional paged-KV D2D copy operation.
    ///
    /// Performs one non-blocking completion poll (failure restoration follows
    /// the existing operation semantics). Pending copies retain pre-images,
    /// leases and fences in the queue until a later owner-thread drain.
    pub fn retire_paged_kv_copy(
        &mut self,
        operation: GpuPagedKvCopyOperation,
    ) -> Result<GpuOwnerRetirementOutcome, GpuError> {
        self.retire_work(RetirableWork::PagedKvCopy(Box::new(operation)))
    }

    fn observation_unchecked(&self) -> GpuOwnerRetirementObservation {
        GpuOwnerRetirementObservation {
            contract_version: GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
            pending: self.pending.len().min(u32::MAX as usize) as u32,
            completed_and_released: self.completed_and_released,
            failed_rolled_back_and_released: self.failed_rolled_back_and_released,
            failed_retained: self.failed_retained,
            total_retired: self
                .completed_and_released
                .saturating_add(self.failed_rolled_back_and_released)
                .saturating_add(self.failed_retained),
        }
    }

    /// Read-only queue snapshot. Fails on a foreign thread without touching
    /// retained handles.
    pub fn observation(&self) -> Result<GpuOwnerRetirementObservation, GpuError> {
        self.ensure_owner_thread()?;
        Ok(self.observation_unchecked())
    }

    /// Poll every retired handle once on the owner thread, non-blockingly.
    ///
    /// Pending handles stay in the queue with all retentions intact. Completed
    /// handles are destroyed/released on the owner thread; rolled-back
    /// transactional failures release their safe resources; failed-retained
    /// handles are disposed through their existing fail-closed `Drop` and
    /// remain quarantined. Repeated drains are idempotent.
    pub fn drain(&mut self) -> Result<GpuOwnerRetirementObservation, GpuError> {
        self.ensure_owner_thread()?;
        let pending = std::mem::take(&mut *self.pending);
        let mut still_pending = Vec::with_capacity(pending.len());
        for mut work in pending {
            let association = work.association();
            let poll = work.poll();
            match poll {
                RetirementPoll::Pending => still_pending.push(work),
                terminal => {
                    drop(work);
                    if let Some(association) = association {
                        association.record_terminal(terminal);
                    }
                    self.record_terminal(terminal);
                }
            }
        }
        self.pending = ManuallyDrop::new(still_pending);
        Ok(self.observation_unchecked())
    }

    /// Drain and verify that no retired work remains pending or failed.
    ///
    /// Returns `GpuError::Busy` while any retired handle is still pending
    /// (leaving it retained in the queue for a later retry), and
    /// `GpuError::DeviceUnavailable` if fail-closed retained failure was
    /// observed. A successful result means every retired handle reached a
    /// safe terminal disposition on the owner thread and the queue may be
    /// dropped.
    pub fn try_shutdown(&mut self) -> Result<GpuOwnerRetirementObservation, GpuError> {
        let observation = self.drain()?;
        if observation.pending != 0 {
            return Err(GpuError::Busy(format!(
                "{} retired GPU handles are still pending completion on the owner thread",
                observation.pending
            )));
        }
        if observation.failed_retained != 0 {
            return Err(GpuError::DeviceUnavailable(
                "retired GPU work failed and was retained fail-closed; process restart required"
                    .to_string(),
            ));
        }
        Ok(observation)
    }

    #[cfg(test)]
    pub(crate) fn retire_synthetic(
        &mut self,
        synthetic: SyntheticRetirable,
    ) -> Result<GpuOwnerRetirementOutcome, GpuError> {
        self.retire_work(RetirableWork::Synthetic(Box::new(synthetic)))
    }
}

impl Drop for GpuOwnerRetirementQueue {
    fn drop(&mut self) {
        if !self.owner_thread_is_current() {
            // Fail closed: ManuallyDrop intentionally leaks retained handles
            // rather than running non-Send destructors on a foreign thread.
            return;
        }
        let _ = self.drain();
        let remaining = std::mem::take(&mut *self.pending);
        // Existing safe Drop semantics: pending handles block on their own
        // completion proof; failed handles retain resources fail-closed. Update
        // any associated session tracker with the actual terminal disposition.
        for work in remaining {
            let association = work.association();
            let terminal = work.finish_blocking();
            if let Some(association) = association {
                association.record_terminal(terminal);
            }
            self.record_terminal(terminal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::safety::process_safety_observation;
    use crate::gpu::{GpuBackend, GpuResourceFence, GpuRuntime};
    use std::cell::Cell;

    struct UnsafeSend<T>(T);
    // Test-only: moves a !Send queue to a foreign thread solely to verify that
    // its entry points reject the foreign thread without touching handles.
    unsafe impl<T> Send for UnsafeSend<T> {}

    fn cpu_fence(recorded: bool) -> (GpuRuntime, GpuResourceFence) {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let stream = runtime.default_stream(cpu).expect("default stream");
        let event = runtime.create_event(cpu).expect("event");
        if recorded {
            event.record(&stream).expect("record event");
        }
        (runtime, GpuResourceFence::from_event(event))
    }

    struct SyntheticState {
        polls: Rc<Cell<u32>>,
        outcome: Rc<Cell<GpuOwnerRetirementOutcome>>,
        drops: Rc<RefCell<Vec<(ThreadId, bool)>>>,
    }

    fn synthetic(state: &SyntheticState, initial: GpuOwnerRetirementOutcome) -> SyntheticRetirable {
        state.outcome.set(initial);
        let polls = Rc::clone(&state.polls);
        let outcome = Rc::clone(&state.outcome);
        let drops = Rc::clone(&state.drops);
        let fail_closed = false;
        SyntheticRetirable {
            poll: Box::new(move || {
                polls.set(polls.get() + 1);
                outcome.get()
            }),
            fail_closed,
            on_drop: Some(Box::new(move |closed| {
                drops.borrow_mut().push((thread::current().id(), closed));
            })),
            association: None,
        }
    }

    #[test]
    fn pending_retirement_retains_until_drain_and_repeated_drain_is_idempotent() {
        let owner = thread::current().id();
        let mut queue = GpuOwnerRetirementQueue::new();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        assert_eq!(
            queue
                .retire_synthetic(synthetic(
                    &state,
                    GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
                ))
                .unwrap(),
            GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
        );
        assert_eq!(state.polls.get(), 1);
        assert!(state.drops.borrow().is_empty());
        let observation = queue.observation().unwrap();
        assert_eq!(observation.contract_version, 1);
        assert_eq!(observation.pending, 1);
        assert_eq!(observation.total_retired, 0);

        // Caller can stop waiting; repeated drains while still pending keep
        // ownership and do not double-account or destroy anything.
        for expected_polls in 2..=4 {
            let observation = queue.drain().unwrap();
            assert_eq!(state.polls.get(), expected_polls);
            assert_eq!(observation.pending, 1);
            assert_eq!(observation.total_retired, 0);
            assert!(state.drops.borrow().is_empty());
        }
        assert!(matches!(queue.try_shutdown(), Err(GpuError::Busy(_))));
        assert_eq!(state.polls.get(), 5);
        assert_eq!(queue.observation().unwrap().pending, 1);
        assert!(state.drops.borrow().is_empty());

        // Completion observed on a later owner-thread drain destroys exactly
        // once, on the owner thread, with no resource release beforehand.
        state
            .outcome
            .set(GpuOwnerRetirementOutcome::CompletedAndReleased);
        let observation = queue.drain().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.completed_and_released, 1);
        assert_eq!(observation.total_retired, 1);
        assert_eq!(state.polls.get(), 6);
        assert_eq!(state.drops.borrow().as_slice(), &[(owner, false)]);
        // Repeated drain is idempotent.
        let repeated = queue.drain().unwrap();
        assert_eq!(repeated, observation);
        assert_eq!(state.polls.get(), 6);
        assert_eq!(state.drops.borrow().len(), 1);
        assert_eq!(queue.try_shutdown().unwrap(), observation);
    }

    #[test]
    fn termination_during_retire_is_immediate_and_drained_on_owner_thread() {
        let owner = thread::current().id();
        let mut queue = GpuOwnerRetirementQueue::new();
        for (outcome, expected_stats) in [
            (GpuOwnerRetirementOutcome::CompletedAndReleased, (1, 0, 0)),
            (
                GpuOwnerRetirementOutcome::FailedRolledBackAndReleased,
                (1, 1, 0),
            ),
            (GpuOwnerRetirementOutcome::FailedRetained, (1, 1, 1)),
        ] {
            let state = SyntheticState {
                polls: Rc::new(Cell::new(0)),
                outcome: Rc::new(Cell::new(outcome)),
                drops: Rc::new(RefCell::new(Vec::new())),
            };
            let mut work = synthetic(&state, outcome);
            if matches!(outcome, GpuOwnerRetirementOutcome::FailedRetained) {
                work.fail_closed = true;
            }
            assert_eq!(queue.retire_synthetic(work).unwrap(), outcome);
            assert_eq!(state.polls.get(), 1);
            assert_eq!(
                state.drops.borrow().as_slice(),
                &[(
                    owner,
                    matches!(outcome, GpuOwnerRetirementOutcome::FailedRetained)
                )]
            );
            let obs = queue.observation().unwrap();
            assert_eq!(obs.pending, 0);
            assert_eq!(
                (
                    obs.completed_and_released,
                    obs.failed_rolled_back_and_released,
                    obs.failed_retained
                ),
                expected_stats
            );
        }
        assert!(matches!(
            queue.try_shutdown(),
            Err(GpuError::DeviceUnavailable(_))
        ));
    }

    #[test]
    fn foreign_thread_access_is_rejected_without_touching_retained_handles() {
        let owner = thread::current().id();
        let mut queue = GpuOwnerRetirementQueue::new();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        queue
            .retire_synthetic(synthetic(
                &state,
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            ))
            .unwrap();
        let wrapped = UnsafeSend(queue);
        let wrapped = std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    let mut wrapped = wrapped;
                    assert!(!wrapped.0.owner_thread_is_current());
                    assert!(matches!(
                        wrapped.0.observation(),
                        Err(GpuError::InvalidState(_))
                    ));
                    assert!(matches!(wrapped.0.drain(), Err(GpuError::InvalidState(_))));
                    assert!(matches!(
                        wrapped.0.try_shutdown(),
                        Err(GpuError::InvalidState(_))
                    ));
                    // Poll/drop state must be untouched by rejected access.
                    wrapped
                })
                .join()
                .expect("foreign thread")
        });
        let mut queue = wrapped.0;
        assert_eq!(state.polls.get(), 1);
        assert!(state.drops.borrow().is_empty());
        assert_eq!(queue.observation().unwrap().pending, 1);
        state
            .outcome
            .set(GpuOwnerRetirementOutcome::CompletedAndReleased);
        let observation = queue.drain().unwrap();
        assert_eq!(observation.completed_and_released, 1);
        assert_eq!(state.drops.borrow().as_slice(), &[(owner, false)]);
    }

    #[test]
    fn queue_drop_with_pending_work_uses_fail_safe_owner_thread_disposition() {
        let owner = thread::current().id();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        {
            let mut queue = GpuOwnerRetirementQueue::new();
            queue
                .retire_synthetic(synthetic(
                    &state,
                    GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
                ))
                .unwrap();
        }
        // Drop re-drains; this synthetic still reports pending, then the
        // existing handle Drop disposition runs on the owner thread.
        assert_eq!(state.polls.get(), 2);
        assert_eq!(state.drops.borrow().as_slice(), &[(owner, false)]);
    }

    #[test]
    fn caller_scope_destruction_before_completion_keeps_retired_work_owned() {
        let owner = thread::current().id();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut queue = {
            // Simulate a caller that submits retirement from a short-lived
            // helper scope and then destroys all of its local state.
            let mut caller_queue = GpuOwnerRetirementQueue::new();
            let mut handle = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
            // Keep the caller's own handle state independent from the queue.
            handle.on_drop = Some(Box::new({
                let drops = Rc::clone(&state.drops);
                move |closed| drops.borrow_mut().push((thread::current().id(), closed))
            }));
            caller_queue.retire_synthetic(handle).unwrap();
            caller_queue
        };
        assert_eq!(state.polls.get(), 1);
        assert!(state.drops.borrow().is_empty());
        assert_eq!(queue.observation().unwrap().pending, 1);
        state
            .outcome
            .set(GpuOwnerRetirementOutcome::CompletedAndReleased);
        let observation = queue.drain().unwrap();
        assert_eq!(observation.completed_and_released, 1);
        assert_eq!(state.drops.borrow().as_slice(), &[(owner, false)]);
    }

    #[test]
    fn completed_async_tensor_retires_with_output_on_owner_thread() {
        let owner = thread::current().id();
        let backend = crate::backend::Backend::open_cpu().expect("CPU backend");
        let output = crate::tensor::Tensor::from_f32(&backend, &[2], &[1.0, 2.0])
            .expect("CPU output tensor");
        let (_runtime, fence) = cpu_fence(true);
        let operation = GpuAsyncOperation::new(fence, Vec::new(), Vec::new(), Vec::new());
        let tensor = GpuAsyncTensor::new(output, operation);
        let mut queue = GpuOwnerRetirementQueue::new();
        assert_eq!(
            queue.retire_async_tensor(tensor).unwrap(),
            GpuOwnerRetirementOutcome::CompletedAndReleased
        );
        let observation = queue.observation().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.completed_and_released, 1);
        assert_eq!(thread::current().id(), owner);
        assert_eq!(queue.try_shutdown().unwrap(), observation);
    }

    #[test]
    fn session_retirement_gate_tracks_pending_drain_and_repeated_shutdown_attempts() {
        let retirement = GpuSessionRetirement::new();
        let initial = retirement.observation().unwrap();
        assert_eq!(
            initial.contract_version,
            GPU_SESSION_RETIREMENT_CONTRACT_VERSION
        );
        assert_eq!(initial.pending, 0);
        assert!(initial.is_clear());
        assert!(retirement.check_shutdown_gate().is_ok());

        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut work = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
        work.association = Some(retirement.association());
        let mut queue = GpuOwnerRetirementQueue::new();
        assert_eq!(
            queue.retire_synthetic(work).unwrap(),
            GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
        );
        let pending = retirement.observation().unwrap();
        assert_eq!(pending.pending, 1);
        assert_eq!(pending.total_retired, 0);
        assert!(!pending.is_clear());

        // An immediate completed retirement from the same session must not
        // decrement the unrelated pending handle's count.
        let immediate_state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(GpuOwnerRetirementOutcome::CompletedAndReleased)),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut immediate = synthetic(
            &immediate_state,
            GpuOwnerRetirementOutcome::CompletedAndReleased,
        );
        immediate.association = Some(retirement.association());
        assert_eq!(
            queue.retire_synthetic(immediate).unwrap(),
            GpuOwnerRetirementOutcome::CompletedAndReleased
        );
        let mixed = retirement.observation().unwrap();
        assert_eq!(mixed.pending, 1);
        assert_eq!(mixed.completed_and_released, 1);
        assert_eq!(mixed.total_retired, 1);
        assert!(!mixed.is_clear());

        // Repeated shutdown attempts remain Busy and leave the session gate
        // and pending handle untouched.
        for _ in 0..3 {
            assert!(matches!(
                retirement.check_shutdown_gate(),
                Err(GpuError::Busy(_))
            ));
            assert_eq!(retirement.observation().unwrap().pending, 1);
            assert_eq!(queue.drain().unwrap().pending, 1);
        }
        assert_eq!(state.drops.borrow().len(), 0);

        state
            .outcome
            .set(GpuOwnerRetirementOutcome::CompletedAndReleased);
        let queue_obs = queue.drain().unwrap();
        assert_eq!(queue_obs.pending, 0);
        assert_eq!(queue_obs.completed_and_released, 2);
        let completed = retirement.observation().unwrap();
        assert_eq!(completed.pending, 0);
        assert_eq!(completed.completed_and_released, 2);
        assert_eq!(completed.total_retired, 2);
        assert!(completed.is_clear());
        assert_eq!(retirement.check_shutdown_gate().unwrap(), completed);
        assert!(queue.try_shutdown().is_ok());
    }

    #[test]
    fn session_retirement_allows_rolled_back_but_blocks_failed_retained() {
        let retirement = GpuSessionRetirement::new();
        let mut queue = GpuOwnerRetirementQueue::new();
        let rolled_back_state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::FailedRolledBackAndReleased,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut rolled_back = synthetic(
            &rolled_back_state,
            GpuOwnerRetirementOutcome::FailedRolledBackAndReleased,
        );
        rolled_back.association = Some(retirement.association());
        assert_eq!(
            queue.retire_synthetic(rolled_back).unwrap(),
            GpuOwnerRetirementOutcome::FailedRolledBackAndReleased
        );
        let obs = retirement.observation().unwrap();
        assert_eq!(obs.pending, 0);
        assert_eq!(obs.failed_rolled_back_and_released, 1);
        assert_eq!(obs.failed_retained, 0);
        assert!(obs.is_clear());
        assert!(retirement.check_shutdown_gate().is_ok());

        let retirement = GpuSessionRetirement::new();
        let failed_state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut failed = synthetic(
            &failed_state,
            GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
        );
        failed.fail_closed = true;
        failed.association = Some(retirement.association());
        assert_eq!(
            queue.retire_synthetic(failed).unwrap(),
            GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
        );
        assert!(matches!(
            retirement.check_shutdown_gate(),
            Err(GpuError::Busy(_))
        ));
        failed_state
            .outcome
            .set(GpuOwnerRetirementOutcome::FailedRetained);
        let queue_obs = queue.drain().unwrap();
        assert_eq!(queue_obs.failed_retained, 1);
        let obs = retirement.observation().unwrap();
        assert_eq!(obs.pending, 0);
        assert_eq!(obs.failed_retained, 1);
        assert_eq!(obs.total_retired, 1);
        assert!(!obs.is_clear());
        assert!(matches!(
            retirement.check_shutdown_gate(),
            Err(GpuError::DeviceUnavailable(_))
        ));
    }

    #[test]
    fn session_retirement_updates_on_queue_drop_and_queue_outliving_session() {
        // Queue dropped before session: blocking Drop finalization updates the
        // session tracker to terminal, allowing shutdown.
        let retirement = GpuSessionRetirement::new();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        {
            let mut queue = GpuOwnerRetirementQueue::new();
            let mut work = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
            work.association = Some(retirement.association());
            queue.retire_synthetic(work).unwrap();
            assert!(matches!(
                retirement.check_shutdown_gate(),
                Err(GpuError::Busy(_))
            ));
        }
        let obs = retirement.observation().unwrap();
        assert_eq!(obs.pending, 0);
        assert_eq!(obs.completed_and_released, 1);
        assert!(obs.is_clear());
        assert!(retirement.check_shutdown_gate().is_ok());

        // Queue Drop after fail-closed synthetic pending records FailedRetained.
        let retirement_failed = GpuSessionRetirement::new();
        let state_failed = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        {
            let mut queue = GpuOwnerRetirementQueue::new();
            let mut work = synthetic(
                &state_failed,
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            );
            work.fail_closed = true;
            work.association = Some(retirement_failed.association());
            queue.retire_synthetic(work).unwrap();
        }
        let obs_failed = retirement_failed.observation().unwrap();
        assert_eq!(obs_failed.pending, 0);
        assert_eq!(obs_failed.failed_retained, 1);
        assert!(matches!(
            retirement_failed.check_shutdown_gate(),
            Err(GpuError::DeviceUnavailable(_))
        ));

        // Queue outlives session: dropping the session owner leaves tracker
        // clones alive through the retired handle and association; later drain
        // updates the still-live tracker without dangling.
        let retirement = GpuSessionRetirement::new();
        let tracker_probe = retirement.association();
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut queue = GpuOwnerRetirementQueue::new();
        let mut work = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
        work.association = Some(retirement.association());
        queue.retire_synthetic(work).unwrap();
        drop(retirement);
        state
            .outcome
            .set(GpuOwnerRetirementOutcome::CompletedAndReleased);
        let queue_obs = queue.drain().unwrap();
        assert_eq!(queue_obs.completed_and_released, 1);
        let tracker_obs = tracker_probe.tracker.borrow().observation();
        assert_eq!(tracker_obs.pending, 0);
        assert_eq!(tracker_obs.completed_and_released, 1);
    }

    #[test]
    fn session_retirement_rejects_foreign_thread_access_and_wrong_thread_queue_drop() {
        let retirement = GpuSessionRetirement::new();
        let wrapped = UnsafeSend(retirement);
        let wrapped = std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    let wrapped = wrapped;
                    assert!(matches!(
                        wrapped.0.observation(),
                        Err(GpuError::InvalidState(_))
                    ));
                    assert!(matches!(
                        wrapped.0.check_shutdown_gate(),
                        Err(GpuError::InvalidState(_))
                    ));
                    wrapped
                })
                .join()
                .expect("foreign thread")
        });
        let retirement = wrapped.0;
        assert_eq!(retirement.observation().unwrap().pending, 0);

        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut queue = GpuOwnerRetirementQueue::new();
        let mut work = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
        work.association = Some(retirement.association());
        queue.retire_synthetic(work).unwrap();
        let wrapped_queue = UnsafeSend(queue);
        std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    // Wrong-thread queue Drop must leak retained handles and
                    // never invoke their non-Send destructors.
                    drop(wrapped_queue);
                })
                .join()
                .expect("foreign-drop thread");
        });
        assert!(state.drops.borrow().is_empty());
        let obs = retirement.observation().unwrap();
        assert_eq!(obs.pending, 1);
        assert!(matches!(
            retirement.check_shutdown_gate(),
            Err(GpuError::Busy(_))
        ));
    }

    #[test]
    fn completed_and_failed_real_async_handles_retire_on_owner_thread() {
        let owner = thread::current().id();
        let mut queue = GpuOwnerRetirementQueue::new();
        let retirement = GpuSessionRetirement::new();
        let (_runtime_completed, completed_fence) = cpu_fence(true);
        let completed = GpuAsyncOperation::new(completed_fence, Vec::new(), Vec::new(), Vec::new())
            .with_retirement_association(Some(retirement.association()));
        assert_eq!(
            queue.retire_async_operation(completed).unwrap(),
            GpuOwnerRetirementOutcome::CompletedAndReleased
        );
        let observation = queue.observation().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.completed_and_released, 1);
        let session_obs = retirement.observation().unwrap();
        assert_eq!(session_obs.pending, 0);
        assert_eq!(session_obs.completed_and_released, 1);
        assert!(retirement.check_shutdown_gate().is_ok());

        // Use a child process because observing an unrecorded completion fence
        // for a submitted async operation latches process quarantine.
        if std::env::var_os("FORGE_RETIREMENT_FAILED_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::retirement::tests::completed_and_failed_real_async_handles_retire_on_owner_thread",
                    "--nocapture",
                ])
                .env("FORGE_RETIREMENT_FAILED_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child retirement failure test failed: {status}"
            );
            return;
        }
        let mut queue = GpuOwnerRetirementQueue::new();
        let retirement = GpuSessionRetirement::new();
        let (_runtime_failed, failed_fence) = cpu_fence(false);
        let failed = GpuAsyncOperation::new(failed_fence, Vec::new(), Vec::new(), Vec::new())
            .with_retirement_association(Some(retirement.association()));
        assert_eq!(
            queue.retire_async_operation(failed).unwrap(),
            GpuOwnerRetirementOutcome::FailedRetained
        );
        let observation = queue.observation().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.failed_retained, 1);
        let session_obs = retirement.observation().unwrap();
        assert_eq!(session_obs.pending, 0);
        assert_eq!(session_obs.failed_retained, 1);
        assert!(!session_obs.is_clear());
        assert!(matches!(
            retirement.check_shutdown_gate(),
            Err(GpuError::DeviceUnavailable(_))
        ));
        assert!(matches!(
            queue.try_shutdown(),
            Err(GpuError::DeviceUnavailable(_))
        ));
        assert!(process_safety_observation().restart_required);
        assert_eq!(thread::current().id(), owner);
    }

    #[test]
    fn unassociated_handle_wrong_thread_queue_drop_is_fail_closed() {
        // Context-created paged copies are intentionally unassociated
        // (`retirement: None`); they use the same queue ownership path.
        let state = SyntheticState {
            polls: Rc::new(Cell::new(0)),
            outcome: Rc::new(Cell::new(
                GpuOwnerRetirementOutcome::PendingOwnerThreadDrain,
            )),
            drops: Rc::new(RefCell::new(Vec::new())),
        };
        let mut queue = GpuOwnerRetirementQueue::new();
        let work = synthetic(&state, GpuOwnerRetirementOutcome::PendingOwnerThreadDrain);
        assert!(work.association.is_none());
        queue.retire_synthetic(work).unwrap();
        let wrapped_queue = UnsafeSend(queue);
        std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    drop(wrapped_queue);
                })
                .join()
                .expect("foreign-drop thread");
        });
        assert_eq!(state.polls.get(), 1);
        assert!(state.drops.borrow().is_empty());
    }
}
