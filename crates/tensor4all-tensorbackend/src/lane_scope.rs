//! Thread-local lane-scope guard preventing lane workers from entering the
//! process-global backend.

use std::cell::Cell;

thread_local! {
    static LANE_SCOPE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

struct LaneScopeGuard;

impl LaneScopeGuard {
    fn enter() -> Self {
        LANE_SCOPE_DEPTH.with(|depth| {
            // INVARIANT: nested lane scopes cannot exceed u32::MAX on any call stack.
            let next = depth.get().checked_add(1).unwrap_or_else(|| {
                crate::invariant_violated(
                    "lane scope depth overflow",
                    "nested lane scope depth exceeded u32::MAX",
                )
            });
            depth.set(next);
        });
        Self
    }
}

impl Drop for LaneScopeGuard {
    fn drop(&mut self) {
        LANE_SCOPE_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

/// Run `f` while marking the current thread as executing inside a lane worker
/// scope.
///
/// Entering any process-global backend or session entry point
/// (`with_default_backend`, `with_default_session`, or backend/session entry
/// points reached through `default_context()`) while inside this scope panics
/// immediately instead of contending with or deadlocking on the process-global
/// backend. The scope depth is restored unconditionally on exit or unwind.
///
/// `default_eager_ctx()` is intentionally left unguarded because it is a
/// lock-free `OnceLock` read by construction and cannot block on the
/// process-global backend. This is not a general exemption; open a separate
/// tracking item if `default_eager_ctx()` ever acquires a lock.
#[doc(hidden)]
pub fn with_lane_scope<R>(f: impl FnOnce() -> R) -> R {
    let _guard = LaneScopeGuard::enter();
    f()
}

#[cfg(feature = "global-defaults")]
#[cold]
#[track_caller]
fn lane_global_backend_forbidden(entry: &str) -> ! {
    crate::invariant_violated(
        "lane worker thread entered process-global backend",
        format!(
            "`{entry}` cannot be called from inside a lane worker thread; \
             use the lane's explicit `Session` (`*_on_session` / `*_in`) instead"
        ),
    )
}

#[cfg(feature = "global-defaults")]
#[track_caller]
pub(crate) fn assert_not_in_lane_scope(entry: &str) {
    // INVARIANT: lane worker callbacks execute exclusively on their lane's
    // explicit `Session` and must never enter the process-global backend.
    if LANE_SCOPE_DEPTH.with(Cell::get) > 0 {
        lane_global_backend_forbidden(entry);
    }
}

#[cfg(test)]
mod tests;
