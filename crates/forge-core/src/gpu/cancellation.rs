//! Additive cancellation and caller-abandonment contract for native GPU work.
//!
//! CUDA stream operations already enqueued cannot be interrupted safely. This
//! module therefore distinguishes pre-submission cancellation (where no native
//! operation exists yet), a cancellation request for an in-flight non-
//! interruptible operation, completion-before-cancellation, explicit caller
//! abandonment with provider-owned completion retention, and fail-closed
//! retention when completion or safety cannot be established.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// Version of the additive cancellation/abandonment contract.
pub const GPU_CANCELLATION_CONTRACT_VERSION: u32 = 1;

const CANCELLATION_ARMED: u8 = 0;
const CANCELLATION_REQUESTED: u8 = 1;
const CANCELLATION_COMMITTED: u8 = 2;

/// Explicit outcome of a cancellation request or caller abandonment.
///
/// No variant claims that an already-enqueued CUDA operation was interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuCancellationOutcome {
    /// Cancellation was accepted before any native operation was submitted.
    CancelledBeforeSubmission,
    /// Cancellation was accepted before native submission after temporary
    /// provider setup; all temporary reservations/streams/resources were
    /// released and no native operation remains.
    CancelledResourcesReleased,
    /// Cancellation was requested after provider submission commitment, but
    /// native execution cannot be interrupted. The operation continues pending
    /// and retains its resources until completion/failure is proven.
    CancellationRequestedNotInterruptible,
    /// The operation had already completed before the cancellation request was
    /// classified. No cancellation occurred; normal completion retentions were
    /// released and terminal facts remain observable.
    CompletedBeforeCancellation,
    /// The caller explicitly abandoned waiting/ownership; provider-owned work
    /// retains its operation/resources until safe completion or failure.
    AbandonedPendingCompletion,
    /// The operation failed with proven quiescence and rollback/release of its
    /// transactional resources (for example paged-KV D08 restoration).
    FailedRolledBack,
    /// Completion or device safety could not be established; ownership is
    /// retained fail-closed and process restart/quarantine applies.
    FailedRetained,
}

/// Reusable pre-submission cancellation request token.
///
/// A token is armed at creation and can be shared across threads through
/// `Clone`. `request_cancel` and the submission commit point linearize through
/// one atomic transition: a request that wins before commit is accepted as
/// `CancelledBeforeSubmission`; a request after commit is reported as
/// `CancellationRequestedNotInterruptible`. A token is single-use for
/// submission once committed.
#[derive(Clone)]
pub struct GpuCancellationRequest {
    state: Arc<AtomicU8>,
}

impl fmt::Debug for GpuCancellationRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuCancellationRequest")
            .field("state", &self.state_name())
            .finish()
    }
}

impl Default for GpuCancellationRequest {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuCancellationRequest {
    /// Create an armed pre-submission cancellation token.
    pub fn new() -> Self {
        Self {
            state: Arc::new(AtomicU8::new(CANCELLATION_ARMED)),
        }
    }

    fn state_name(&self) -> &'static str {
        match self.state.load(Ordering::Acquire) {
            CANCELLATION_ARMED => "armed",
            CANCELLATION_REQUESTED => "cancellation_requested",
            CANCELLATION_COMMITTED => "submission_committed",
            _ => "invalid",
        }
    }

    /// Request cancellation.
    ///
    /// Returns `CancelledBeforeSubmission` if the token is still armed or was
    /// already cancelled before submission. Once a submission has committed,
    /// returns `CancellationRequestedNotInterruptible` without fabricating
    /// cancellation of native work.
    pub fn request_cancel(&self) -> GpuCancellationOutcome {
        loop {
            match self.state.compare_exchange(
                CANCELLATION_ARMED,
                CANCELLATION_REQUESTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return GpuCancellationOutcome::CancelledBeforeSubmission,
                Err(CANCELLATION_REQUESTED) => {
                    return GpuCancellationOutcome::CancelledBeforeSubmission
                }
                Err(CANCELLATION_COMMITTED) => {
                    return GpuCancellationOutcome::CancellationRequestedNotInterruptible
                }
                Err(_) => continue,
            }
        }
    }

    /// True only when cancellation won before submission commitment.
    pub fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Acquire) == CANCELLATION_REQUESTED
    }

    pub(crate) fn try_commit(&self) -> GpuCancellationCommit {
        loop {
            match self.state.compare_exchange(
                CANCELLATION_ARMED,
                CANCELLATION_COMMITTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return GpuCancellationCommit::Committed,
                Err(CANCELLATION_REQUESTED) => {
                    return GpuCancellationCommit::CancelledBeforeSubmission
                }
                Err(CANCELLATION_COMMITTED) => return GpuCancellationCommit::AlreadyCommitted,
                Err(_) => continue,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuCancellationCommit {
    Committed,
    CancelledBeforeSubmission,
    AlreadyCommitted,
}

/// Result of an additive cancellable provider submission.
#[derive(Debug)]
pub enum GpuCancellableSubmission<T> {
    /// The operation was submitted to the provider and returned normally.
    Submitted(T),
    /// Cancellation won before native submission; no native operation exists.
    Cancelled(GpuCancellationOutcome),
}

impl<T> GpuCancellableSubmission<T> {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled(_))
    }

    pub fn cancellation_outcome(&self) -> Option<GpuCancellationOutcome> {
        match self {
            Self::Submitted(_) => None,
            Self::Cancelled(outcome) => Some(*outcome),
        }
    }

    pub fn submitted(self) -> Option<T> {
        match self {
            Self::Submitted(value) => Some(value),
            Self::Cancelled(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn pre_submission_cancel_is_idempotent_and_commit_after_cancel_is_rejected() {
        let request = GpuCancellationRequest::default();
        assert_eq!(
            request.request_cancel(),
            GpuCancellationOutcome::CancelledBeforeSubmission
        );
        assert!(request.is_cancelled());
        assert_eq!(
            request.request_cancel(),
            GpuCancellationOutcome::CancelledBeforeSubmission
        );
        assert_eq!(
            request.try_commit(),
            GpuCancellationCommit::CancelledBeforeSubmission
        );
    }

    #[test]
    fn committed_token_reports_non_interruptible_and_rejects_reuse() {
        let request = GpuCancellationRequest::new();
        assert_eq!(request.try_commit(), GpuCancellationCommit::Committed);
        assert!(!request.is_cancelled());
        assert_eq!(
            request.request_cancel(),
            GpuCancellationOutcome::CancellationRequestedNotInterruptible
        );
        assert_eq!(
            request.try_commit(),
            GpuCancellationCommit::AlreadyCommitted
        );
    }

    #[test]
    fn cancel_commit_race_is_atomic_and_consistent() {
        for _ in 0..256 {
            let request = GpuCancellationRequest::new();
            let barrier = Arc::new(Barrier::new(2));
            let (commit, cancelled) = std::thread::scope(|scope| {
                let cancel_request = request.clone();
                let cancel_barrier = Arc::clone(&barrier);
                let cancel_thread = scope.spawn(move || {
                    cancel_barrier.wait();
                    cancel_request.request_cancel()
                });
                barrier.wait();
                let commit = request.try_commit();
                let cancelled = cancel_thread.join().expect("cancel thread");
                (commit, cancelled)
            });
            match commit {
                GpuCancellationCommit::Committed => {
                    assert_eq!(
                        cancelled,
                        GpuCancellationOutcome::CancellationRequestedNotInterruptible
                    );
                }
                GpuCancellationCommit::CancelledBeforeSubmission => {
                    assert_eq!(cancelled, GpuCancellationOutcome::CancelledBeforeSubmission);
                }
                GpuCancellationCommit::AlreadyCommitted => {
                    panic!("single-use token was already committed");
                }
            }
        }
    }
}
