//! North-Mini chat session, cache budgets, and memory pressure monitoring.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use inkwell_backend_metal::MetalBackend;
use inkwell_chat::ChatSession;
use inkwell_core::ModelArchitecture as _;
use inkwell_gguf::GgufFile;
use inkwell_model_northmini::{AttentionWeightCache, Cohere2ChatTemplate, NorthMiniModel};
use inkwell_tokenizer_bpe::BpeTokenizer;

use crate::stats::{TurnStats, physical_ram_bytes};

/// Fixed context ceiling, matching the model's `sliding_window`.
/// `KvCache::with_capacity` needs a fixed capacity up front, and
/// `LayerKvCache::append` asserts against it — so this is a *physical*
/// bound, the one a turn must stop at. It is handed to the chat session
/// as its context limit, which is what ends an uncapped generation.
pub const MAX_CONTEXT_TOKENS: usize = 4096;
/// The HTTP server's per-request cap. The REPL sets its own (none by
/// default): a server request has no user at a terminal to press Ctrl-C.
pub const MAX_NEW_TOKENS_PER_TURN: usize = 512;

pub struct NorthMiniSession {
    model: NorthMiniModel,
    backend: MetalBackend,
    kv_cache: inkwell_core::KvCache,
    expert_cache: inkwell_gguf::ByteQuotaCache,
    gpu_expert_cache: inkwell_core::ExpertGpuCache,
    ram_watch: RamWatchState,
    embd_handle: Option<inkwell_core::DeviceHandle>,
    path: PathBuf,
    gguf: GgufFile,
    chat: ChatSession<BpeTokenizer, Cohere2ChatTemplate>,
    /// Timings of the most recent turn, filled in by
    /// [`NorthMiniSession::respond_streaming`]'s decode-step closure.
    last: TurnStats,
}

/// Reads a cache budget in bytes from `var`, falling back to `default`
/// when unset or unparsable. Lets a 16 GB machine shrink the caches
/// under memory pressure without a rebuild.
fn budget_from_env(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Default cache budgets scaled to physical RAM: expert cache gets 25%
/// of RAM (capped at 4 GiB), GPU-resident expert cache gets 15% (capped
/// at 2560 MiB). A machine with less RAM than the old fixed defaults
/// shrinks the caches automatically; a bigger machine still caps out —
/// cache growth isn't a speedup lever here, just headroom.
fn budget_defaults(phys_bytes: usize) -> (usize, usize) {
    const EXPERT_CAP: usize = 4 * 1024 * 1024 * 1024;
    const GPU_CAP: usize = 2560 * 1024 * 1024;
    let expert = (phys_bytes / 4).min(EXPERT_CAP);
    let gpu = (phys_bytes * 15 / 100).min(GPU_CAP);
    (expert, gpu)
}

/// A cache-budget decision from one RAM-watcher tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamWatchDecision {
    /// Shrink to this many bytes (always < current, >= the floor).
    Shrink(usize),
    /// Grow to this many bytes (always > current, <= the startup
    /// default).
    Restore(usize),
    /// No budget change this tick.
    Hold,
}

/// Smallest a watched budget is ever shrunk to, regardless of pressure.
/// Below this, a cache stops being useful faster than it stops being
/// safe, so the watcher leaves it alone.
const RAM_WATCH_MIN_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Pure decision for one RAM-watcher tick: whether/how to resize a
/// single cache's byte budget given the current free-memory reading.
///
/// `ticks_above` is the number of *consecutive* prior ticks (including
/// this one, i.e. already incremented by the caller) where free memory
/// was above `2 * floor_mb`; restoring only happens once that streak
/// reaches 3, so one bad tick right after a spike doesn't yo-yo the
/// budget back up.
///
/// Shrinking is immediate (no hysteresis) and steps down 25% of the
/// current budget per tick, clamped to `RAM_WATCH_MIN_BUDGET_BYTES`.
/// Restoring steps up 25% of `startup_default` per tick, clamped to
/// `startup_default` — a shrunk cache never grows past what it started
/// with.
#[must_use]
fn watcher_decision(
    free_mb: u64,
    current_budget: usize,
    startup_default: usize,
    floor_mb: u64,
    ticks_above: u32,
) -> RamWatchDecision {
    if free_mb < floor_mb {
        let stepped = (current_budget / 4) * 3; // -25%, integer-safe
        let shrunk = stepped.max(RAM_WATCH_MIN_BUDGET_BYTES).min(current_budget);
        return if shrunk < current_budget {
            RamWatchDecision::Shrink(shrunk)
        } else {
            RamWatchDecision::Hold
        };
    }

    if free_mb > floor_mb.saturating_mul(2) && ticks_above >= 3 {
        let step = (startup_default / 4).max(1);
        let restored = current_budget.saturating_add(step).min(startup_default);
        return if restored > current_budget {
            RamWatchDecision::Restore(restored)
        } else {
            RamWatchDecision::Hold
        };
    }

    RamWatchDecision::Hold
}

/// Total physical RAM currently free, in MiB, parsed from `vm_stat`
/// (boring, no unsafe: same `std::process::Command` approach as
/// [`physical_ram_bytes`]). "Free" here is free + speculative pages —
/// speculative pages are reclaimable without I/O, so they count as
/// available headroom the same way the kernel treats them.
///
/// Returns `None` on any parse or exec failure (missing binary,
/// unexpected format, non-macOS): the watcher treats that as "disable
/// silently for this tick", never a panic and never a busy-loop.
#[cfg(target_os = "macos")]
fn free_ram_mb() -> Option<u64> {
    let out = std::process::Command::new("vm_stat").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut lines = text.lines();
    let header = lines.next()?;
    let page_size: u64 = header
        .split("page size of ")
        .nth(1)?
        .split(' ')
        .next()?
        .parse()
        .ok()?;

    // Free+speculative alone undercounts: macOS parks reclaimable
    // memory as inactive/purgeable, which Activity Monitor (rightly)
    // counts as available. Undercounting made the watcher shrink
    // budgets on a machine with gigabytes to spare.
    let mut pages_available = 0u64;
    for line in text.lines() {
        for prefix in [
            "Pages free",
            "Pages speculative",
            "Pages inactive",
            "Pages purgeable",
        ] {
            if let Some(v) = vm_stat_pages(line, prefix) {
                pages_available += v;
            }
        }
    }
    Some(pages_available * page_size / (1024 * 1024))
}

#[cfg(target_os = "macos")]
fn vm_stat_pages(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    rest.trim_start_matches(':')
        .trim()
        .trim_end_matches('.')
        .parse()
        .ok()
}

#[cfg(not(target_os = "macos"))]
fn free_ram_mb() -> Option<u64> {
    None
}

/// Runtime RAM-pressure watcher for the two expert-cache budgets. Polled
/// from inside the existing decode loop (see [`NorthMiniSession::respond_streaming`])
/// rather than from a background thread: the caches it resizes live on
/// the session's own thread and aren't `Sync`, so a thread fighting over
/// them would need the ownership restructuring this task explicitly
/// avoids. A cheap poll every [`Self::INTERVAL_TOKENS`] decode steps is
/// close enough to the plan's "every ~5s" for a single-user REPL/server
/// turn loop.
struct RamWatchState {
    floor_mb: u64,
    startup_expert_budget: usize,
    startup_gpu_budget: usize,
    current_expert_budget: usize,
    current_gpu_budget: usize,
    ticks_above: u32,
    tokens_since_check: u32,
}

impl RamWatchState {
    /// Decode steps between RAM checks. `vm_stat` is a process spawn;
    /// checking every token would add that cost to every decode step.
    /// Every 16 steps is a few seconds at North-Mini's current decode
    /// rate, in the spirit of the plan's ~5s background-thread tick.
    const INTERVAL_TOKENS: u32 = 16;

    fn new(startup_expert_budget: usize, startup_gpu_budget: usize) -> Self {
        let floor_mb = budget_from_env("INKWELL_RAM_FLOOR_MB", 1024) as u64;
        Self {
            floor_mb,
            startup_expert_budget,
            startup_gpu_budget,
            current_expert_budget: startup_expert_budget,
            current_gpu_budget: startup_gpu_budget,
            ticks_above: 0,
            tokens_since_check: 0,
        }
    }

    /// Call once per decode step. Every `INTERVAL_TOKENS` calls, reads
    /// free RAM and applies a shrink/restore decision to both caches.
    /// A missing/unparsable `vm_stat` reading just skips this tick.
    fn maybe_tick<B: inkwell_core::ComputeBackend>(
        &mut self,
        expert_cache: &mut inkwell_gguf::ByteQuotaCache,
        gpu_expert_cache: &mut inkwell_core::ExpertGpuCache,
        backend: &mut B,
    ) {
        self.tokens_since_check += 1;
        if self.tokens_since_check < Self::INTERVAL_TOKENS {
            return;
        }
        self.tokens_since_check = 0;

        let Some(free_mb) = free_ram_mb() else {
            return;
        };

        self.ticks_above = if free_mb > self.floor_mb.saturating_mul(2) {
            self.ticks_above + 1
        } else {
            0
        };

        match watcher_decision(
            free_mb,
            self.current_expert_budget,
            self.startup_expert_budget,
            self.floor_mb,
            self.ticks_above,
        ) {
            RamWatchDecision::Shrink(new) | RamWatchDecision::Restore(new) => {
                expert_cache.set_budget_bytes(new);
                self.current_expert_budget = new;
            }
            RamWatchDecision::Hold => {}
        }

        match watcher_decision(
            free_mb,
            self.current_gpu_budget,
            self.startup_gpu_budget,
            self.floor_mb,
            self.ticks_above,
        ) {
            RamWatchDecision::Shrink(new) | RamWatchDecision::Restore(new) => {
                // GPU eviction can fail (backend error); a watcher tick
                // is best-effort maintenance, never worth aborting
                // decode over, so just leave the budget at its old
                // value on error and retry next tick.
                if gpu_expert_cache.set_budget_bytes(new, backend).is_ok() {
                    self.current_gpu_budget = new;
                }
            }
            RamWatchDecision::Hold => {}
        }
    }
}

pub fn default_gguf_path() -> PathBuf {
    std::env::var("INKWELL_GGUF_PATH").map_or_else(
        |_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf")
        },
        PathBuf::from,
    )
}

/// Loads the real GGUF file, all 49 layers' weights, and builds a fresh
/// chat session. Blocking and slow (weight load) — call once at process
/// start, not per request.
///
/// # Panics
///
/// Panics if the GGUF can't be opened or parsed, if its tokenizer
/// metadata is unusable, or if a layer's weights fail to load: there is
/// no half-loaded model worth returning, and every caller would only
/// print the message and exit.
#[must_use]
pub fn boot(path: PathBuf) -> NorthMiniSession {
    let gguf = {
        let f = File::open(&path).unwrap_or_else(|e| {
            panic!(
                "open {}: {e}\nset INKWELL_GGUF_PATH or place the file at models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf",
                path.display()
            )
        });
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = MetalBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_all_layers(&path, &gguf, &mut backend, &mut attn_cache)
        .expect("load all layers' weights");

    let kv_dim = model.kv_dim();
    let head_dim = model.head_dim();
    let kv_cache = inkwell_core::KvCache::with_capacity(
        model.num_layers(),
        MAX_CONTEXT_TOKENS,
        kv_dim,
        head_dim,
    );
    let (expert_default, gpu_default) = budget_defaults(physical_ram_bytes());
    let expert_cache = inkwell_gguf::ByteQuotaCache::new(budget_from_env(
        "INKWELL_EXPERT_CACHE_BYTES",
        expert_default,
    ));
    let gpu_expert_cache =
        inkwell_core::ExpertGpuCache::new(budget_from_env("INKWELL_GPU_CACHE_BYTES", gpu_default));
    let mut chat = ChatSession::new(tokenizer, Cohere2ChatTemplate, MAX_NEW_TOKENS_PER_TURN);
    // The KV cache is allocated for exactly this many positions and
    // asserts on overflow: the session refuses to generate past it
    // rather than let a turn run into a panic.
    chat.set_context_limit(MAX_CONTEXT_TOKENS);
    // The watcher's "startup default" ceiling is the actual configured
    // budget (post env-override), not the physical-RAM-scaled default:
    // an operator who explicitly raised or lowered a budget via env var
    // still wants the watcher to respect that as the max to restore to.
    let ram_watch =
        RamWatchState::new(expert_cache.budget_bytes(), gpu_expert_cache.budget_bytes());

    NorthMiniSession {
        model,
        backend,
        kv_cache,
        expert_cache,
        gpu_expert_cache,
        ram_watch,
        embd_handle: None,
        path,
        gguf,
        chat,
        last: TurnStats::default(),
    }
}

impl NorthMiniSession {
    /// How many KV positions are already committed — `context window
    /// full` check belongs to the caller (REPL and server both need it,
    /// with different user-facing messages).
    #[must_use]
    pub fn kv_position(&self) -> usize {
        self.model
            .gpu_kv_len()
            .unwrap_or_else(|| self.kv_cache.len())
    }

    /// Releases the persistent GPU KV cache. Call before dropping the
    /// session (the REPL does this on `/model` and on exit).
    ///
    /// # Panics
    ///
    /// Panics if the backend rejects releasing a persistent KV handle,
    /// which would mean a GPU allocation is being leaked — not
    /// something to swallow at teardown.
    pub fn shutdown(&mut self) {
        self.model
            .free_gpu_kv_cache(&mut self.backend)
            .expect("free GPU KV cache on exit");
    }

    /// Timings of the last response.
    #[must_use]
    pub fn last_turn_stats(&self) -> TurnStats {
        self.last
    }

    /// Optional per-turn generation cap, from the REPL's `/tokens N`.
    /// `0` means no cap: the turn then ends at a stop token, at
    /// [`MAX_CONTEXT_TOKENS`], or at a Ctrl-C.
    pub fn set_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.chat.set_max_new_tokens(max_new_tokens);
    }

    /// Watches `flag` once per generated token: set it (from a signal
    /// handler, say) and the current turn stops cleanly, closing itself
    /// exactly as a stop token would.
    pub fn set_interrupt(&mut self, flag: &'static std::sync::atomic::AtomicBool) {
        self.chat.set_interrupt(flag);
    }

    /// Why the last turn stopped.
    #[must_use]
    pub fn last_stop_reason(&self) -> inkwell_chat::StopReason {
        self.chat.last_stop_reason()
    }

    /// Starts a new conversation on the already-loaded weights: frees
    /// the persistent GPU KV cache, replaces the CPU one with an empty
    /// cache of the same shape, and forgets the turn history. The
    /// weights, the expert caches and the tokenizer stay exactly where
    /// they are — this is `/clear`, not a reload.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the backend rejects releasing the
    /// persistent KV handles.
    pub fn reset_conversation(&mut self) -> std::io::Result<()> {
        self.model.free_gpu_kv_cache(&mut self.backend)?;
        self.kv_cache = inkwell_core::KvCache::with_capacity(
            self.model.num_layers(),
            MAX_CONTEXT_TOKENS,
            self.model.kv_dim(),
            self.model.head_dim(),
        );
        self.chat.reset();
        self.last = TurnStats::default();
        Ok(())
    }

    /// The three dimensions a saved session is only valid against.
    #[must_use]
    pub fn fingerprint(&self) -> crate::session_file::Fingerprint {
        crate::session_file::Fingerprint {
            hidden_dim: self.model.hidden_dim(),
            num_layers: self.model.num_layers(),
            vocab_size: inkwell_core::Tokenizer::vocab_size(self.chat.tokenizer()),
        }
    }

    /// The conversation, with **no** device state.
    ///
    /// North-Mini's decode KV cache lives on the GPU behind a persistent
    /// handle the model owns; there is no readback path for it, and
    /// adding one to reach into `inkwell-backend-metal` for a REPL
    /// convenience is not worth the coupling when this model's prefill is
    /// seconds, not minutes. Version 1 therefore saves the turn history
    /// and the token ids, and [`Self::load_session_file`] rebuilds the
    /// cache by re-prefilling them in a single forward pass. Inkling —
    /// the model whose prefill is the actual problem — gets the full
    /// zero-prefill treatment.
    #[must_use]
    pub fn to_session_file(&self) -> crate::session_file::SessionFile {
        crate::session_file::SessionFile {
            model: "northmini".to_string(),
            fingerprint: self.fingerprint(),
            // What the cache actually holds, which is not always
            // `token_ids.len()`: a turn stopped by `/tokens`, the context
            // ceiling or Ctrl-C records its last generated id without
            // ever feeding it to the model.
            kv_len: self.kv_position(),
            history: self.chat.history().to_vec(),
            token_ids: self.chat.token_ids().to_vec(),
            state: None,
        }
    }

    /// Installs a saved conversation: clears the current one, re-prefills
    /// the saved token ids in one forward pass, and restores the turn
    /// history so the next turn is templated as a continuation.
    ///
    /// Returns how many tokens were re-prefilled — the REPL says so
    /// rather than claim a zero-prefill load this model cannot do.
    ///
    /// # Errors
    ///
    /// Returns an error if the file belongs to another model or
    /// checkpoint, if it needs more positions than the context window
    /// holds, or if the re-prefill forward pass fails. A failed load
    /// leaves the session cleared, never half-restored.
    pub fn load_session_file(
        &mut self,
        file: &crate::session_file::SessionFile,
    ) -> std::io::Result<usize> {
        file.check("northmini", self.fingerprint())?;
        if file.kv_len > MAX_CONTEXT_TOKENS {
            return Err(std::io::Error::other(format!(
                "session needs {} positions, the context window holds {MAX_CONTEXT_TOKENS}",
                file.kv_len
            )));
        }
        if file.kv_len > file.token_ids.len() {
            return Err(std::io::Error::other(
                "session file is inconsistent: more cached positions than token ids",
            ));
        }

        // Replace, never accumulate: the old KV cache is released before
        // the replay allocates the new one.
        self.reset_conversation()?;

        let replay = &file.token_ids[..file.kv_len];
        if !replay.is_empty() {
            let Self {
                model,
                backend,
                kv_cache,
                expert_cache,
                gpu_expert_cache,
                path,
                gguf,
                ..
            } = self;
            let x = model.embed_tokens(replay);
            // The KV cache is the only thing wanted here, so the logits
            // projection the live prefill also runs is skipped: it feeds
            // sampling, not the cache.
            model.forward_all_layers(
                &x,
                replay.len(),
                path,
                gguf,
                backend,
                Some(kv_cache),
                expert_cache,
                gpu_expert_cache,
            )?;
        }

        self.chat
            .restore(file.history.clone(), file.token_ids.clone());
        self.last = TurnStats::default();
        Ok(replay.len())
    }

    /// Runs one multi-turn chat exchange: encodes `message` against the
    /// running conversation, decodes greedily until a stop token or
    /// `MAX_NEW_TOKENS_PER_TURN`, calling `on_delta` with each newly
    /// generated text fragment as it's produced.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any forward pass, logits computation or
    /// device dispatch fails; the conversation is left as it was.
    pub fn respond_streaming(
        &mut self,
        message: &str,
        mut on_delta: impl FnMut(&str),
    ) -> std::io::Result<String> {
        let Self {
            model,
            backend,
            kv_cache,
            expert_cache,
            gpu_expert_cache,
            ram_watch,
            embd_handle,
            path,
            gguf,
            chat,
            last,
        } = self;

        // The first `decode_step` call carries the whole templated turn
        // (prefill); every later one carries a single token (decode).
        // Splitting the wall clock at that boundary is the only timing
        // this adds — the decode path itself is untouched.
        *last = TurnStats::default();
        chat.respond_streaming(
            message,
            |ids| {
                let seq_len = ids.len();
                let step_started = std::time::Instant::now();
                // Cheap RAM-pressure poll ahead of this step's forward
                // pass: on the session's own thread, no background
                // thread fighting the caches for ownership (see
                // `RamWatchState`'s doc comment for why).
                ram_watch.maybe_tick(expert_cache, gpu_expert_cache, backend);
                let x = model.embed_tokens(ids);
                let hidden = model.forward_all_layers(
                    &x,
                    seq_len,
                    path,
                    gguf,
                    backend,
                    Some(kv_cache),
                    expert_cache,
                    gpu_expert_cache,
                )?;
                let logits =
                    model.compute_logits(&hidden, seq_len, path, gguf, backend, embd_handle)?;
                let vocab_size = logits.len() / seq_len;
                let last_row = &logits[(seq_len - 1) * vocab_size..seq_len * vocab_size];
                let next =
                    u32::try_from(inkwell_core::argmax(last_row)).map_err(std::io::Error::other);
                let elapsed = step_started.elapsed();
                if last.prefill_tokens == 0 {
                    last.prefill_tokens = seq_len;
                    last.prefill = elapsed;
                } else {
                    last.decode_tokens += 1;
                    last.decode += elapsed;
                }
                next
            },
            |_text_so_far, delta| on_delta(delta),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{RamWatchDecision, budget_defaults, budget_from_env, watcher_decision};

    const GIB: usize = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;

    #[test]
    fn watcher_shrinks_25_percent_under_the_floor() {
        // free 500 MiB < floor 1024 MiB → shrink 2 GiB by 25%.
        let decision = watcher_decision(500, 2 * GIB, 4 * GIB, 1024, 0);
        assert_eq!(decision, RamWatchDecision::Shrink(2 * GIB / 4 * 3));
    }

    #[test]
    fn watcher_clamps_shrink_at_the_configured_minimum() {
        // Already at the 256 MiB floor: 75% of it is below the floor,
        // so the watcher holds rather than shrinking further.
        let decision = watcher_decision(100, 256 * MIB, 4 * GIB, 1024, 0);
        assert_eq!(decision, RamWatchDecision::Hold);
    }

    #[test]
    fn watcher_holds_between_floor_and_twice_floor() {
        // free is above the floor but not above 2x floor: no pressure,
        // no confirmed recovery either.
        let decision = watcher_decision(1500, 2 * GIB, 4 * GIB, 1024, 5);
        assert_eq!(decision, RamWatchDecision::Hold);
    }

    #[test]
    fn watcher_hysteresis_needs_three_consecutive_ticks_above() {
        // free > 2x floor, but only 1 or 2 consecutive ticks so far:
        // hold, don't restore yet.
        assert_eq!(
            watcher_decision(3000, 2 * GIB, 4 * GIB, 1024, 1),
            RamWatchDecision::Hold
        );
        assert_eq!(
            watcher_decision(3000, 2 * GIB, 4 * GIB, 1024, 2),
            RamWatchDecision::Hold
        );
        // 3rd consecutive tick above 2x floor → restore a step.
        assert_eq!(
            watcher_decision(3000, 2 * GIB, 4 * GIB, 1024, 3),
            RamWatchDecision::Restore(2 * GIB + 4 * GIB / 4)
        );
    }

    #[test]
    fn watcher_never_restores_past_the_startup_default() {
        // Already within one step of the default: restoring clamps at
        // the default rather than overshooting it.
        let almost_default = 4 * GIB - 10 * MIB;
        let decision = watcher_decision(3000, almost_default, 4 * GIB, 1024, 3);
        assert_eq!(decision, RamWatchDecision::Restore(4 * GIB));
    }

    #[test]
    fn watcher_holds_once_fully_restored_to_the_default() {
        let decision = watcher_decision(3000, 4 * GIB, 4 * GIB, 1024, 3);
        assert_eq!(decision, RamWatchDecision::Hold);
    }

    #[test]
    fn budget_defaults_scale_with_physical_ram_and_cap() {
        // 8 GiB: expert = phys/4 = 2 GiB (under the 4 GiB cap); gpu =
        // phys*15% = 1.2 GiB (under the 2560 MiB cap).
        assert_eq!(budget_defaults(8 * GIB), (2 * GIB, 8 * GIB * 15 / 100));

        // 16 GiB: expert = phys/4 = 4 GiB, exactly at the cap; gpu =
        // phys*15% ~= 2.4 GiB, still under the 2560 MiB cap.
        assert_eq!(budget_defaults(16 * GIB), (4 * GIB, 16 * GIB * 15 / 100));

        // 32 GiB: expert would be 8 GiB but caps at 4 GiB; gpu would be
        // 4.8 GiB but caps at 2560 MiB.
        assert_eq!(budget_defaults(32 * GIB), (4 * GIB, 2560 * MIB));
    }

    #[test]
    fn budget_from_env_parses_override_and_falls_back() {
        // SAFETY: `INKWELL_TEST_BUDGET` is a name unique to this test;
        // no other code reads or writes it.
        #[allow(unsafe_code)]
        unsafe {
            // Unset → default.
            std::env::remove_var("INKWELL_TEST_BUDGET");
            assert_eq!(budget_from_env("INKWELL_TEST_BUDGET", 42), 42);
            // Set → parsed bytes.
            std::env::set_var("INKWELL_TEST_BUDGET", "1073741824");
            assert_eq!(budget_from_env("INKWELL_TEST_BUDGET", 42), 1_073_741_824);
            // Garbage → default (never panic at startup for a typo).
            std::env::set_var("INKWELL_TEST_BUDGET", "lots");
            assert_eq!(budget_from_env("INKWELL_TEST_BUDGET", 42), 42);
            std::env::remove_var("INKWELL_TEST_BUDGET");
        }
    }
}
