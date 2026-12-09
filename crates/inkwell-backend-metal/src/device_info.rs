//! One cheap, read-only fact-finding call: the system default Metal
//! device's name and memory budget, for the CLI splash. No pipeline
//! compilation, no buffers, no command queue — just `MTLCreateSystemDefaultDevice`
//! plus three property reads, so it's safe to call once at REPL startup
//! without the cost `Gpu::new` pays to compile the shader library.

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

/// `(device name, recommended max working set size in bytes, currently
/// allocated bytes)`. `recommendedMaxWorkingSetSize` is Apple's own budget
/// figure for unified memory — the honest number to show, not "VRAM".
/// `None` if this machine has no Metal device at all (never expected on the
/// macOS builds that link this crate, but a splash line is never worth a
/// panic over).
#[must_use]
pub fn device_summary() -> Option<(String, u64, u64)> {
    let device = MTLCreateSystemDefaultDevice()?;
    let name = device.name().to_string();
    let budget = device.recommendedMaxWorkingSetSize();
    let allocated = device.currentAllocatedSize() as u64;
    Some((name, budget, allocated))
}

#[cfg(test)]
mod tests {
    use super::device_summary;

    /// Real call, no mocking — every machine this crate builds on has a
    /// Metal device. On an M1 Pro with 16 GB it comes back
    /// `("Apple M1 Pro", 12713115648, ...)`: a nonempty name and a budget
    /// in the multi-GB range, not zero.
    #[test]
    fn device_summary_reports_a_real_named_device_with_a_nonzero_budget() {
        let (name, budget, _allocated) = device_summary().expect("no Metal device on this build");
        assert!(!name.trim().is_empty(), "device name must not be blank");
        assert!(
            budget >= 512 * 1024 * 1024,
            "recommendedMaxWorkingSetSize implausibly small: {budget}"
        );
    }
}
