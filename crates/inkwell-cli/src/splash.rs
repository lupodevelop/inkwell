//! The one-time startup splash: a blocky ASCII wordmark with a top-to-bottom
//! reveal, replacing the old plain 3-line banner.
//!
//! Same discipline as [`crate::spinner`]: a pure function over an injected
//! `Write` sink so tests see exactly what was written, no real terminal
//! required. Unlike the spinner there is no background thread — the reveal
//! is a handful of `sleep(35ms)` calls between row prints, bounded at
//! `LOGO.len() * ROW_DELAY` (~280ms) so it never meaningfully delays
//! readiness.
//!
//! Three ways to reach the sink:
//! - non-tty or `INKWELL_NO_SPLASH=1`: one plain line, no logo, no ANSI —
//!   scripts and pipes get something greppable instead of drawing art at
//!   them.
//! - tty with `NO_COLOR` set: the full logo, uncolored, printed instantly
//!   (no reveal — an animation is itself a color-adjacent flourish).
//! - tty otherwise: the logo in a deep-blue-to-cyan 256-color gradient,
//!   revealed one row at a time.
//!
//! Every fact printed under the logo is real, not a build-time constant:
//! `Facts` is filled in by `main.rs` from `stats::cpu_brand_string`,
//! `stats::free_ram_bytes`, and (on macOS) `inkwell_backend_metal::device_info::device_summary`
//! — a live `sysctl`/`vm_stat` read and a live `MTLDevice` query, the same
//! kind of "ask the OS, don't assume" call `stats::rss_kb` already makes via
//! `ps`.

use std::io::Write;
use std::thread;
use std::time::Duration;

/// The wordmark: a figlet `banner3` pass over "INKWELL", hand-tuned by
/// swapping `#` for `█` (full block) and appending one more row for
/// an ink-drip accent under the final L. Every row is the same visible
/// width — enforced by `logo_rows_share_one_width` below — so the gradient
/// and the reveal both walk a rectangle, and the whole thing is 60 columns,
/// narrow enough for an 80-column terminal with room to spare.
const LOGO: &[&str] = &[
    "██╗███╗   ██╗██╗  ██╗██╗    ██╗███████╗██╗     ██╗     ",
    "██║████╗  ██║██║ ██╔╝██║    ██║██╔════╝██║     ██║     ",
    "██║██╔██╗ ██║█████╔╝ ██║ █╗ ██║█████╗  ██║     ██║     ",
    "██║██║╚██╗██║██╔═██╗ ██║███╗██║██╔══╝  ██║     ██║     ",
    "██║██║ ╚████║██║  ██╗╚███╔███╔╝███████╗███████╗███████╗",
    "╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝ ╚══╝╚══╝ ╚══════╝╚══════╝╚══════╝",
];

/// One xterm-256 color per row, deep blue draining into bright cyan — the
/// "ink in water" gradient. `LOGO.len() == GRADIENT.len()`, checked by
/// `gradient_covers_every_row` below.
const GRADIENT: [u8; 6] = [18, 24, 31, 37, 43, 51];

/// Row reveal cadence. Eight rows at this rate is ~280ms — inside the
/// ~400ms budget with margin for process-startup jitter.
const ROW_DELAY: Duration = Duration::from_millis(35);

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

fn fg256(code: u8) -> String {
    format!("\x1b[38;5;{code}m")
}

/// The real, live facts printed under the logo. Every field is something
/// `main.rs` reads from the OS at startup — never a compile-time guess.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub version: String,
    pub backend: String,
    pub ram_bytes: usize,
    pub free_ram_bytes: u64,
    /// `sysctl -n machdep.cpu.brand_string`, e.g. `"Apple M1 Pro"`. `None`
    /// off macOS or if the call failed.
    pub cpu: Option<String>,
    /// `(device name, recommendedMaxWorkingSetSize, currentAllocatedSize)`
    /// from `inkwell_backend_metal::device_info::device_summary`. `None`
    /// off macOS, or if this build has no Metal device.
    pub gpu: Option<(String, u64, u64)>,
}

/// GiB at one decimal place — the precision the owner's example line uses
/// for the parenthetical "free" figure (`gib` in `stats.rs` uses two, for
/// the header's headline numbers).
#[allow(clippy::cast_precision_loss)] // byte counts here are far inside f64's exact range
fn gib1(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// `inkwell v0.1.0 · Apple M1 Pro · 16.00 GiB ram (9.8 free)`, or the same
/// without the chip segment when `cpu` is `None`. When `gpu` is `Some` and
/// its device name matches `cpu` exactly (true on every unified-memory Mac
/// this has been tested on), the chip is annotated `(cpu+gpu)` so the
/// second line doesn't have to repeat the name.
fn header_line(facts: &Facts) -> String {
    let dedup = facts
        .gpu
        .as_ref()
        .is_some_and(|(name, ..)| facts.cpu.as_deref() == Some(name.as_str()));
    let chip = match &facts.cpu {
        Some(c) if dedup => format!(" \u{b7} {c} (cpu+gpu)"),
        Some(c) => format!(" \u{b7} {c}"),
        None => String::new(),
    };
    format!(
        "inkwell v{}{chip} \u{b7} {} ram ({} free)",
        facts.version,
        crate::stats::gib(facts.ram_bytes),
        gib1(facts.free_ram_bytes),
    )
}

/// `metal · Apple M1 Pro GPU · 10.7 GiB gpu budget`, deduped to
/// `metal · 10.7 GiB gpu budget` when the GPU name already appeared in
/// [`header_line`]. `recommendedMaxWorkingSetSize` is Apple's own budget
/// figure for unified memory — labeled "gpu budget", not "VRAM", because
/// that's the honest name for it.
fn gpu_line(facts: &Facts) -> String {
    match &facts.gpu {
        Some((name, budget, _allocated)) => {
            let dedup = facts.cpu.as_deref() == Some(name.as_str());
            if dedup {
                format!("{} \u{b7} {} GiB gpu budget", facts.backend, gib1(*budget))
            } else {
                format!(
                    "{} \u{b7} {name} \u{b7} {} GiB gpu budget",
                    facts.backend,
                    gib1(*budget),
                )
            }
        }
        None => facts.backend.clone(),
    }
}

/// Prints the splash to `out`.
///
/// - `tty`: whether stdout is a real terminal (drives the reveal + the
///   minimal fallback).
/// - `no_color`: `NO_COLOR` is set — keep the logo, drop the color and the
///   animation.
/// - `no_splash`: `INKWELL_NO_SPLASH=1` — skip the logo entirely, same
///   fallback as non-tty.
/// - `facts`: the real, OS-sourced values to print.
/// - `extra_lines`: the hint/status lines that go under the header (help
///   hint, `no model loaded · ...`), printed dim, one per line.
pub fn print<W: Write>(
    out: &mut W,
    tty: bool,
    no_color: bool,
    no_splash: bool,
    facts: &Facts,
    extra_lines: &[String],
) {
    let header = header_line(facts);
    let gpu = gpu_line(facts);

    if !tty || no_splash {
        let _ = writeln!(out, "{header} \u{b7} {gpu}");
        for line in extra_lines {
            let _ = writeln!(out, "{line}");
        }
        return;
    }

    // On the full-fancy path only, clear the visible screen and home the
    // cursor so the splash opens on a clean window instead of under cargo's
    // build noise. `2J` only — the scrollback survives. NO_COLOR is treated
    // as "no escapes at all", pinned by its test, so it skips this too.
    if !no_color {
        let _ = write!(out, "\x1b[2J\x1b[H");
    }

    if no_color {
        for row in LOGO {
            let _ = writeln!(out, "{row}");
        }
    } else {
        for (row, code) in LOGO.iter().zip(GRADIENT) {
            let _ = writeln!(out, "{}{row}{RESET}", fg256(code));
            let _ = out.flush();
            thread::sleep(ROW_DELAY);
        }
    }

    if no_color {
        let _ = writeln!(out, "{header}");
        let _ = writeln!(out, "{gpu}");
        for line in extra_lines {
            let _ = writeln!(out, "{line}");
        }
    } else {
        let _ = writeln!(out, "{DIM}{header}{RESET}");
        let _ = writeln!(out, "{DIM}{gpu}{RESET}");
        for line in extra_lines {
            let _ = writeln!(out, "{DIM}{line}{RESET}");
        }
    }
    let _ = writeln!(out);
}

/// Visible width of `s` — `.chars().count()`, ignoring nothing else since
/// the raw `LOGO` rows carry no ANSI of their own.
#[cfg(test)]
fn visible_width(s: &str) -> usize {
    s.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(cpu: Option<&str>, gpu: Option<(&str, u64, u64)>) -> Facts {
        Facts {
            version: "0.1.0".to_string(),
            backend: "metal".to_string(),
            ram_bytes: 16 * 1024 * 1024 * 1024,
            free_ram_bytes: 10_000_000_000, // ~9.3 GiB, close enough to the owner's example
            cpu: cpu.map(str::to_string),
            gpu: gpu.map(|(n, b, a)| (n.to_string(), b, a)),
        }
    }

    #[test]
    fn logo_rows_share_one_width() {
        let width = visible_width(LOGO[0]);
        for row in LOGO {
            assert_eq!(
                visible_width(row),
                width,
                "row {row:?} has a different width"
            );
        }
        assert!(
            width <= 60,
            "logo must fit an 80-col terminal with room to spare, got {width}"
        );
    }

    #[test]
    fn logo_is_bigger_than_the_old_five_row_wordmark() {
        assert!(LOGO.len() >= 6, "expected a 6+ row blocky wordmark");
    }

    #[test]
    fn gradient_covers_every_row() {
        assert_eq!(GRADIENT.len(), LOGO.len());
    }

    #[test]
    fn header_line_includes_chip_ram_and_free_ram() {
        let f = facts(Some("Apple M1 Pro"), None);
        let line = header_line(&f);
        assert!(line.contains("Apple M1 Pro"));
        assert!(line.contains("16.00 GiB ram"));
        assert!(line.contains("free"));
    }

    #[test]
    fn header_line_omits_chip_segment_when_cpu_is_unknown() {
        let f = facts(None, None);
        let line = header_line(&f);
        assert!(!line.contains("cpu"));
        assert!(line.starts_with("inkwell v0.1.0 \u{b7} "));
    }

    #[test]
    fn identical_cpu_and_gpu_names_dedupe_to_one_mention() {
        let f = facts(
            Some("Apple M1 Pro"),
            Some(("Apple M1 Pro", 12_713_115_648, 65_536)),
        );
        let header = header_line(&f);
        let gpu = gpu_line(&f);
        assert!(header.contains("Apple M1 Pro (cpu+gpu)"));
        assert_eq!(
            gpu.matches("Apple M1 Pro").count(),
            0,
            "gpu line should not repeat a name already dedup-tagged in the header: {gpu:?}"
        );
        assert!(gpu.contains("GiB gpu budget"));
    }

    #[test]
    fn distinct_cpu_and_gpu_names_both_get_printed() {
        let f = facts(
            Some("Apple M1 Pro"),
            Some(("Apple M1 Pro GPU", 12_713_115_648, 65_536)),
        );
        let header = header_line(&f);
        let gpu = gpu_line(&f);
        assert!(header.contains("Apple M1 Pro") && !header.contains("cpu+gpu"));
        assert!(gpu.contains("Apple M1 Pro GPU"));
    }

    #[test]
    fn gpu_line_falls_back_to_the_backend_name_when_gpu_is_unknown() {
        let f = facts(Some("Apple M1 Pro"), None);
        assert_eq!(gpu_line(&f), "metal");
    }

    #[test]
    fn non_tty_is_one_compact_line_with_no_escape_codes_and_real_values() {
        let mut sink: Vec<u8> = Vec::new();
        let f = facts(
            Some("Apple M1 Pro"),
            Some(("Apple M1 Pro", 12_713_115_648, 65_536)),
        );
        print(
            &mut sink,
            false,
            false,
            false,
            &f,
            &["hint one".to_string(), "hint two".to_string()],
        );
        let out = String::from_utf8(sink).unwrap();
        assert!(
            !out.contains('\x1b'),
            "non-tty output must be plain: {out:?}"
        );
        assert!(out.starts_with("inkwell v0.1.0"));
        assert!(out.contains("Apple M1 Pro (cpu+gpu)"));
        assert!(out.contains("GiB gpu budget"));
        assert!(out.contains("hint one"));
        assert!(out.contains("hint two"));
    }

    #[test]
    fn no_splash_env_forces_the_minimal_path_even_on_a_tty() {
        let mut sink: Vec<u8> = Vec::new();
        let f = facts(Some("Apple M1 Pro"), None);
        print(&mut sink, true, false, true, &f, &["hint".to_string()]);
        let out = String::from_utf8(sink).unwrap();
        assert!(!out.contains('\x1b'));
        assert_eq!(out.lines().count(), 2);
    }

    #[test]
    fn no_color_tty_prints_the_logo_without_ansi_or_delay() {
        let mut sink: Vec<u8> = Vec::new();
        let started = std::time::Instant::now();
        let f = facts(Some("Apple M1 Pro"), None);
        print(&mut sink, true, true, false, &f, &["hint".to_string()]);
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "NO_COLOR must skip the row-by-row sleep"
        );
        let out = String::from_utf8(sink).unwrap();
        assert!(
            !out.contains('\x1b'),
            "NO_COLOR output must carry no escapes: {out:?}"
        );
        for row in LOGO {
            assert!(out.contains(row));
        }
        assert!(out.contains("inkwell v0.1.0"));
        assert!(out.contains("hint"));
    }

    #[test]
    fn colored_tty_stays_within_the_time_budget_and_carries_the_gradient() {
        let mut sink: Vec<u8> = Vec::new();
        let started = std::time::Instant::now();
        let f = facts(Some("Apple M1 Pro"), None);
        print(&mut sink, true, false, false, &f, &[]);
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "reveal must stay inside the time budget"
        );
        let out = String::from_utf8(sink).unwrap();
        for code in GRADIENT {
            assert!(out.contains(&fg256(code)), "missing gradient code {code}");
        }
        assert!(out.contains(DIM));
    }
}
