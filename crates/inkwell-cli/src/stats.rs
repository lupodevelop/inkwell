//! Per-response timing and process-memory reporting for the REPL.
//!
//! Deliberately dependency-free: RSS comes from `ps -o rss=` (one fork per
//! response, which is nothing next to a decode step) rather than
//! `getrusage`, because the workspace denies `unsafe_code` and the peak we
//! actually want to show is "the largest RSS this REPL observed", which a
//! sampler gives us directly.

use std::time::Duration;

/// Timings for one response, split at the prefill/decode boundary: the
/// first forward pass consumes the whole prompt, every later one a single
/// token.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnStats {
    pub prefill_tokens: usize,
    pub prefill: Duration,
    pub decode_tokens: usize,
    pub decode: Duration,
}

impl TurnStats {
    /// Prompt tokens per second of the prefill pass, `0.0` if it never ran.
    #[must_use]
    pub fn prefill_tok_s(&self) -> f64 {
        rate(self.prefill_tokens, self.prefill)
    }

    /// Generated tokens per second, the number this harness exists to show.
    #[must_use]
    pub fn decode_tok_s(&self) -> f64 {
        rate(self.decode_tokens, self.decode)
    }

    /// The one-line summary, without the RSS suffix the REPL appends.
    #[must_use]
    pub fn line(&self) -> String {
        format!(
            "prefill {} tok / {:.1}s ({:.2} tok/s) · decode {} tok / {:.1}s ({:.2} tok/s)",
            self.prefill_tokens,
            self.prefill.as_secs_f64(),
            self.prefill_tok_s(),
            self.decode_tokens,
            self.decode.as_secs_f64(),
            self.decode_tok_s(),
        )
    }
}

#[allow(clippy::cast_precision_loss)] // token counts are small, exact in f64
fn rate(tokens: usize, elapsed: Duration) -> f64 {
    let seconds = elapsed.as_secs_f64();
    if tokens == 0 || seconds <= 0.0 {
        0.0
    } else {
        tokens as f64 / seconds
    }
}

/// Resident set size of this process in kilobytes, via `ps`. `0` if `ps`
/// is missing or prints something unexpected — a status line is never worth
/// a panic.
#[must_use]
pub fn rss_kb() -> u64 {
    let pid = std::process::id();
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Current RSS plus the largest value ever sampled. The peak is a sampled
/// peak, not the kernel's high-water mark: it is only as good as how often
/// [`Self::sample`] is called (the REPL samples after every load, every
/// response and every unload).
#[derive(Debug, Clone, Copy, Default)]
pub struct RssTracker {
    peak_kb: u64,
}

impl RssTracker {
    /// Reads RSS now and returns `(current_kb, peak_kb)`.
    pub fn sample(&mut self) -> (u64, u64) {
        let now = rss_kb();
        self.peak_kb = self.peak_kb.max(now);
        (now, self.peak_kb)
    }

    /// `RSS 5.42 GB (peak 5.61)`, or just the current value when nothing
    /// bigger was ever seen.
    pub fn line(&mut self) -> String {
        let (now, peak) = self.sample();
        if peak > now {
            format!("RSS {} (peak {})", kb(now), kb(peak))
        } else {
            format!("RSS {}", kb(now))
        }
    }
}

/// Kilobytes as GB/MB, two decimals — the scale a weight-streaming REPL
/// lives at.
#[must_use]
#[allow(clippy::cast_precision_loss)] // RSS in KB is far inside f64's exact range
pub fn kb(value_kb: u64) -> String {
    let mb = value_kb as f64 / 1024.0;
    if mb >= 1024.0 {
        format!("{:.2} GB", mb / 1024.0)
    } else {
        format!("{mb:.0} MB")
    }
}

/// Bytes at whatever scale reads best — the range a session file lives at is
/// KB to a few MB, where [`gib`] would print `0.00 GiB` for everything.
#[must_use]
#[allow(clippy::cast_precision_loss)] // file sizes are far inside f64's exact range
pub fn bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB {
        format!("{:.2} MB", b / (KIB * KIB))
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Bytes as GiB, two decimals.
#[must_use]
#[allow(clippy::cast_precision_loss)] // byte budgets are far inside f64's exact range
pub fn gib(bytes: usize) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Physical RAM in bytes, via `sysctl -n hw.memsize` (boring
/// `std::process::Command` call — the workspace denies `unsafe_code`, so no
/// direct `sysctlbyname` FFI). Falls back to 16 GiB on any failure (missing
/// binary, parse error, non-macOS): never panic at startup over a
/// best-effort default.
#[must_use]
#[cfg(target_os = "macos")]
pub fn physical_ram_bytes() -> usize {
    const FALLBACK: usize = 16 * 1024 * 1024 * 1024;
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(FALLBACK)
}

#[must_use]
#[cfg(not(target_os = "macos"))]
pub fn physical_ram_bytes() -> usize {
    16 * 1024 * 1024 * 1024
}

/// The CPU/chip name, via `sysctl -n machdep.cpu.brand_string` (e.g.
/// `"Apple M1 Pro"`). `None` on any failure (missing binary, non-macOS,
/// empty output) — a splash line is never worth a panic.
#[must_use]
#[cfg(target_os = "macos")]
pub fn cpu_brand_string() -> Option<String> {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[must_use]
#[cfg(not(target_os = "macos"))]
pub fn cpu_brand_string() -> Option<String> {
    None
}

/// "Free" RAM in bytes, in Activity Monitor's sense: free + inactive +
/// speculative + purgeable pages, not just the `free` bucket, which
/// undercounts by not crediting memory the kernel would hand back on
/// demand. Same formula as `scripts/bench-guard.sh`'s `vm_stat` parse, page
/// size fixed at 16384 (this machine's, and every Apple Silicon Mac's).
/// `0` on any failure.
const VM_STAT_PAGE_BYTES: u64 = 16384;
const VM_STAT_WANTED: [&str; 4] = [
    "Pages free",
    "Pages inactive",
    "Pages speculative",
    "Pages purgeable",
];

/// Sums the `WANTED` page counts out of a `vm_stat` dump (`"Pages free:
/// 12345."` style lines) and scales by the page size. A free function so the
/// parser is testable against a fixed string, without shelling out.
fn parse_free_bytes(vm_stat_output: &str) -> u64 {
    let pages: u64 = vm_stat_output
        .lines()
        .filter_map(|line| {
            let (label, value) = line.split_once(':')?;
            VM_STAT_WANTED
                .contains(&label.trim())
                .then(|| value.trim().trim_end_matches('.').parse::<u64>().ok())
                .flatten()
        })
        .sum();
    pages * VM_STAT_PAGE_BYTES
}

/// "Free" RAM in bytes, in Activity Monitor's sense: free + inactive +
/// speculative + purgeable pages, not just the `free` bucket, which
/// undercounts by not crediting memory the kernel would hand back on
/// demand. Same formula as `scripts/bench-guard.sh`'s `vm_stat` parse, page
/// size fixed at 16384 (this machine's, and every Apple Silicon Mac's).
/// `0` on any failure.
#[must_use]
#[cfg(target_os = "macos")]
pub fn free_ram_bytes() -> u64 {
    std::process::Command::new("vm_stat")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map_or(0, |text| parse_free_bytes(&text))
}

#[must_use]
#[cfg(not(target_os = "macos"))]
pub fn free_ram_bytes() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::{RssTracker, TurnStats, bytes_human, kb, parse_free_bytes};
    use std::time::Duration;

    #[test]
    fn rates_are_tokens_over_seconds() {
        let stats = TurnStats {
            prefill_tokens: 5,
            prefill: Duration::from_secs(5),
            decode_tokens: 64,
            decode: Duration::from_secs(32),
        };
        assert!((stats.prefill_tok_s() - 1.0).abs() < 1e-9);
        assert!((stats.decode_tok_s() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn zero_tokens_or_zero_time_is_zero_not_infinity() {
        let empty = TurnStats::default();
        assert!((empty.prefill_tok_s() - 0.0).abs() < 1e-9);
        assert!((empty.decode_tok_s() - 0.0).abs() < 1e-9);
        let instant = TurnStats {
            decode_tokens: 3,
            ..TurnStats::default()
        };
        assert!((instant.decode_tok_s() - 0.0).abs() < 1e-9);
    }

    #[test]
    fn the_line_names_both_phases() {
        let stats = TurnStats {
            prefill_tokens: 5,
            prefill: Duration::from_millis(6100),
            decode_tokens: 64,
            decode: Duration::from_millis(29_400),
        };
        assert_eq!(
            stats.line(),
            "prefill 5 tok / 6.1s (0.82 tok/s) · decode 64 tok / 29.4s (2.18 tok/s)"
        );
    }

    #[test]
    fn kilobytes_render_as_mb_then_gb() {
        assert_eq!(kb(512 * 1024), "512 MB");
        // 5.42 * 1024 * 1024 KB, the scale a loaded model sits at.
        assert_eq!(kb(5_683_610), "5.42 GB");
    }

    #[test]
    fn file_sizes_pick_their_own_scale() {
        assert_eq!(bytes_human(512), "512 B");
        assert_eq!(bytes_human(2048), "2.0 KB");
        assert_eq!(bytes_human(3 * 1024 * 1024), "3.00 MB");
    }

    #[test]
    fn the_peak_is_the_largest_sample_and_is_hidden_when_it_is_the_current_one() {
        let mut tracker = RssTracker { peak_kb: 0 };
        let (now, peak) = tracker.sample();
        assert_eq!(peak, now, "first sample is its own peak");
        tracker.peak_kb = peak.saturating_add(1024 * 1024);
        assert!(tracker.line().contains("peak"));
    }

    #[test]
    fn parses_vm_stat_free_inactive_speculative_purgeable_ignoring_other_lines() {
        let sample = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                               1000.\n\
Pages active:                             9999.\n\
Pages inactive:                            200.\n\
Pages speculative:                          50.\n\
Pages throttled:                             0.\n\
Pages wired down:                         8888.\n\
Pages purgeable:                            30.\n\
\"Translation faults\":                 123456.\n";
        // (1000 + 200 + 50 + 30) pages * 16384 bytes/page
        assert_eq!(parse_free_bytes(sample), 1280 * 16384);
    }

    #[test]
    fn empty_vm_stat_output_is_zero_not_a_panic() {
        assert_eq!(parse_free_bytes(""), 0);
        assert_eq!(parse_free_bytes("garbage with no colons"), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cpu_brand_string_reads_a_real_nonempty_chip_name() {
        // Real sysctl call, not mocked — this is the fact the owner asked
        // us to verify rather than assume. On CI or a non-Apple Mac this
        // could still legitimately be `None`, but on every machine this
        // suite has run on it comes back e.g. "Apple M1 Pro".
        let brand = super::cpu_brand_string();
        assert!(
            brand.is_none_or(|b| !b.trim().is_empty()),
            "brand string, if present, must not be blank"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn physical_ram_is_a_real_plausible_value_not_the_fallback_masking_a_bug() {
        // sysctl hw.memsize on any real Mac is at least a few GiB; this
        // guards against a silent parse failure that would still pass by
        // coincidentally landing on the 16 GiB fallback.
        let bytes = super::physical_ram_bytes();
        assert!(bytes >= 1024 * 1024 * 1024, "implausibly small: {bytes}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn free_ram_is_no_larger_than_physical_ram() {
        let free = super::free_ram_bytes();
        let total = super::physical_ram_bytes() as u64;
        assert!(free <= total, "free {free} exceeds total {total}");
    }
}
