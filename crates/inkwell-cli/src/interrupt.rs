//! Ctrl-C that ends the current *generation*, not the process.
//!
//! One process-wide [`AtomicBool`], one SIGINT handler that does nothing but
//! store `true` into it (a relaxed store is async-signal-safe; nothing else
//! here would be), and the decode loops that read it once per token. The
//! REPL clears it before every turn, so "the flag is set" always means "the
//! user interrupted *this* turn".
//!
//! ## What Ctrl-C does at the idle prompt
//!
//! Nothing visible, until the next Enter. `BufRead::read_line` retries on
//! `EINTR` inside `read_until`, so the read resumes on its own whether or
//! not the handler is installed with `SA_RESTART` — measured on macOS 25.6
//! with a sigaction handler and `sa_flags = 0`: the read did not return at
//! the signal, only when input arrived. The REPL therefore checks the flag
//! *after* `read_line` returns and prints the "/quit per uscire" hint then.
//! The case that matters — Ctrl-C during a long generation — is unaffected:
//! the flag is read once per token, not by the terminal.

use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// The flag the decode loops watch. Handed to
/// `ChatSession::set_interrupt`, which reads it once per generated token.
#[must_use]
pub fn flag() -> &'static AtomicBool {
    &INTERRUPTED
}

/// Whether a SIGINT has arrived since the last [`reset`].
#[must_use]
pub fn is_set() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Clears the flag. Called before each turn and after each hint, so a stale
/// Ctrl-C never kills the *next* generation.
pub fn reset() {
    INTERRUPTED.store(false, Ordering::Relaxed);
}

/// Installs the SIGINT handler. Idempotent, and a no-op off unix — there
/// the REPL simply keeps the default "Ctrl-C kills the process" behaviour.
#[cfg(unix)]
pub fn install() {
    // SAFETY: `sigaction` is the documented way to install a signal
    // handler; `action` is a zeroed, fully initialised `libc::sigaction`,
    // the mask is emptied before use, and `on_sigint` is an `extern "C"`
    // function whose whole body is one relaxed atomic store — which is
    // async-signal-safe, unlike anything that allocates or locks.
    #[allow(unsafe_code)]
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigint as *const () as usize;
        // No SA_RESTART: it would not help anyway (see the module header),
        // and leaving it off keeps interruptible syscalls interruptible.
        action.sa_flags = 0;
        libc::sigemptyset(&raw mut action.sa_mask);
        libc::sigaction(libc::SIGINT, &raw const action, std::ptr::null_mut());
    }
}

#[cfg(unix)]
extern "C" fn on_sigint(_signal: libc::c_int) {
    // The entire handler. Nothing that allocates, locks or prints.
    INTERRUPTED.store(true, Ordering::Relaxed);
}

#[cfg(not(unix))]
pub fn install() {}

#[cfg(test)]
mod tests {
    use super::{flag, is_set, reset};
    use std::sync::atomic::Ordering;

    /// One test, not two: the flag is process-wide, so two tests touching
    /// it would race under the default parallel test runner.
    #[test]
    fn the_flag_round_trips_and_a_real_sigint_sets_it_instead_of_killing_us() {
        reset();
        assert!(!is_set());
        flag().store(true, Ordering::Relaxed);
        assert!(
            is_set(),
            "the decode loops read the same flag `flag()` hands out"
        );
        reset();
        assert!(!is_set());

        #[cfg(unix)]
        {
            super::install();
            // SAFETY: raising SIGINT in-process, with our own handler
            // installed just above; the handler only stores into an atomic.
            #[allow(unsafe_code)]
            unsafe {
                libc::raise(libc::SIGINT);
            }
            assert!(
                is_set(),
                "the process must survive and the flag must be set"
            );
            reset();
        }
    }
}
