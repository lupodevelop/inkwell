//! Inkling-Small chat session for the REPL.
//!
//! A turn is templated with [`InklingChatTemplate`] — Inkling's GGUF carries
//! a real `tokenizer.chat_template`, and sending it a raw prompt is what made
//! it leak reasoning into the answer and then degenerate. The setup (llama.cpp
//! kernels on, adaptive device-cache budget, declared resident block) is
//! exactly the one `crates/inkwell-model-inkling/examples/real-token.rs`
//! uses — this module adds no inference logic of its own, only timing,
//! streaming and turn bookkeeping around the same calls.
//!
//! If the loaded GGUF's tokenizer does not register the chat control tokens
//! as single ids, [`InklingSession::boot`] says so and the session falls back
//! to the old raw-completion behaviour rather than send a mangled prompt.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[cfg(not(target_os = "macos"))]
use inkwell_backend_cuda::CudaBackend as Backend;
#[cfg(target_os = "macos")]
use inkwell_backend_metal::MetalBackend as Backend;
use inkwell_chat::{ChatSession, StopReason};
use inkwell_core::{ExpertGpuCache, Tokenizer as _};
use inkwell_model_inkling::real::StreamingInkling;
use inkwell_model_inkling::{
    InklingChatTemplate, InklingControlTokens, InklingState, InklingTrace, SectionTracker,
};
use inkwell_tokenizer_bpe::BpeTokenizer;

use crate::session_file::{Fingerprint, SessionFile};
use crate::stats::TurnStats;

/// Which block of the model's turn a streamed fragment belongs to — the REPL
/// paints reasoning differently from the answer.
pub use inkwell_model_inkling::Section;

/// Context ceiling used when the GGUF does not declare
/// `inkling.context_length`. The real Inkling-Small does declare it
/// (1 048 576), so this only ever applies to a stripped or synthetic file.
const FALLBACK_CONTEXT_TOKENS: usize = 4096;

/// Where the split set lives unless `INKWELL_INKLING_GGUF` says otherwise.
/// Points at shard 1; [`StreamingInkling::open`] finds the rest.
#[must_use]
pub fn default_gguf_path() -> PathBuf {
    std::env::var("INKWELL_INKLING_GGUF").map_or_else(
        |_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/UD-IQ1_S/Inkling-Small-UD-IQ1_S-00001-of-00003.gguf")
        },
        PathBuf::from,
    )
}

/// Reports the forward pass reaching a new layer, so a cold first token
/// (minutes, not seconds) shows where it is instead of looking hung.
/// Records nothing else: both detail tags are off, so this costs one
/// comparison per tag.
struct LayerProgress<'a> {
    last_layer: i32,
    sink: &'a mut dyn FnMut(usize),
}

impl InklingTrace for LayerProgress<'_> {
    fn record(&mut self, layer: i32, _tag: &str, _index: usize, _values: &[f32]) {
        if layer != self.last_layer {
            self.last_layer = layer;
            if let Ok(layer) = usize::try_from(layer) {
                (self.sink)(layer);
            }
        }
    }

    fn wants_attention_detail(&self) -> bool {
        false
    }

    fn wants_router_detail(&self) -> bool {
        false
    }
}

/// Everything one loaded Inkling holds: the model (its own prefetch and
/// route-prediction threads), the backend that owns every GPU buffer, and
/// the device cache that indexes them. Dropping this drops all three
/// together, which is what makes `/model` switching RAM-safe — see
/// [`InklingSession::shutdown`].
pub struct InklingSession {
    model: StreamingInkling,
    backend: Backend,
    cache: ExpertGpuCache,
    state: InklingState,
    /// Owns the tokenizer, the turn history and the stop-token ids. Used for
    /// the chat path; the raw path borrows only its tokenizer.
    chat: ChatSession<BpeTokenizer, InklingChatTemplate>,
    /// `None` when the GGUF's tokenizer does not register Inkling's chat
    /// control tokens as single ids — the session then stays a raw
    /// completion, as it was before the template existed.
    control: Option<InklingControlTokens>,
    last: TurnStats,
    num_layers: usize,
    /// `inkling.context_length` from the GGUF: how many positions the
    /// sequence state may hold at all. [`InklingState`]'s KV and shortconv
    /// histories are growable `Vec`s, so nothing else bounds them — RAM is
    /// the practical limit long before this one on the real 1 M-token model.
    context_limit: usize,
    /// Optional per-turn cap (`/tokens N`); `0` means no cap. The chat path
    /// keeps its own copy inside [`ChatSession`]; this one is for the raw
    /// completion path, which has no stop tokens at all.
    max_new_tokens: usize,
    /// The raw-completion path's stop reason. The chat path's lives in
    /// [`ChatSession`]; [`Self::last_stop_reason`] returns whichever ran.
    raw_stop: StopReason,
    last_turn_was_chat: bool,
    interrupt: Option<&'static AtomicBool>,
}

impl InklingSession {
    /// Opens the split set, builds the tokenizer from shard 1's own
    /// metadata, and declares the resident block against a device cache
    /// sized from physical RAM. Weights are read lazily, so this is fast:
    /// the first token is where the loading time actually goes.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the shards can't be opened or indexed, or if
    /// the GGUF has no usable `tokenizer.ggml.*` metadata.
    pub fn boot(path: &Path) -> io::Result<Self> {
        let header = {
            let f = std::fs::File::open(path)?;
            inkwell_gguf::GgufFile::parse(std::io::BufReader::new(f))
                .map_err(|e| io::Error::other(e.to_string()))?
        };
        let tokenizer =
            BpeTokenizer::from_gguf(&header).map_err(|e| io::Error::other(e.to_string()))?;
        // The model crate does not parse this key (it is not needed for a
        // forward pass), so read it here rather than widen `InklingConfig`.
        let context_limit = header
            .metadata_u64("inkling.context_length")
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(FALLBACK_CONTEXT_TOKENS);
        drop(header);

        let model = StreamingInkling::open(path).map_err(|e| io::Error::other(e.to_string()))?;
        let num_layers = model.config().num_layers;

        // On Metal, Inkling opts into the llama.cpp-derived GEMV kernels; the
        // backend defaults to the bit-stable ones. Same policy, same env
        // override, as `examples/real-token.rs` — the decision is per model,
        // never a backend default.
        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
        let mut backend = Backend::new();
        #[cfg(target_os = "macos")]
        backend
            .set_llamacpp_kernels(!std::env::var("INKWELL_LCPP_KERNELS").is_ok_and(|v| v == "0"));

        #[cfg(all(feature = "experimental-grouped-prefill", target_os = "macos"))]
        backend.set_moe_command_graph(
            std::env::var("INKWELL_MOE_GRAPH").is_ok_and(|value| value == "1"),
        );

        let mut cache = ExpertGpuCache::new(model.device_cache_budget_bytes_for(&backend));
        model.declare_resident_weights(&mut cache);
        let state = model.new_state();

        // Fail soft: a GGUF whose tokenizer splits the control tokens would
        // get a prompt full of literal `<`, `|`, `message`… fragments, which
        // is worse than no template at all.
        let control = InklingControlTokens::from_tokenizer(&tokenizer);
        if control.is_none() {
            eprintln!(
                "warning: Inkling's chat control tokens are not in this GGUF's tokenizer \
                 — staying in raw completion mode"
            );
        }
        // No length default: `0` is "no cap", so a turn ends at one of
        // Inkling's real stop tokens, at the context ceiling, or at Ctrl-C.
        let mut chat = ChatSession::new(tokenizer, InklingChatTemplate, 0);
        chat.set_context_limit(context_limit);

        Ok(Self {
            model,
            backend,
            cache,
            state,
            chat,
            control,
            last: TurnStats::default(),
            num_layers,
            context_limit,
            max_new_tokens: 0,
            raw_stop: StopReason::default(),
            last_turn_was_chat: true,
            interrupt: None,
        })
    }

    /// Whether this session templates its turns. `false` means the GGUF's
    /// tokenizer was missing control tokens and the session degraded to raw
    /// completion — the REPL words `/clear` and the prompt accordingly.
    #[must_use]
    pub fn is_chat(&self) -> bool {
        self.control.is_some()
    }

    /// Optional per-turn generation cap, from the REPL's `/tokens N`. `0`
    /// means no cap: a turn then ends at a stop token, at the GGUF's
    /// context length, or at a Ctrl-C.
    pub fn set_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.max_new_tokens = max_new_tokens;
        self.chat.set_max_new_tokens(max_new_tokens);
    }

    /// Watches `flag` once per generated token on *both* paths (chat and
    /// raw completion): setting it ends the current turn cleanly.
    pub fn set_interrupt(&mut self, flag: &'static AtomicBool) {
        self.interrupt = Some(flag);
        self.chat.set_interrupt(flag);
    }

    fn interrupted(&self) -> bool {
        self.interrupt
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Why the last turn stopped, from whichever path ran it.
    #[must_use]
    pub fn last_stop_reason(&self) -> StopReason {
        if self.last_turn_was_chat {
            self.chat.last_stop_reason()
        } else {
            self.raw_stop
        }
    }

    /// The GGUF's `inkling.context_length`: the hard ceiling on positions
    /// this session's sequence state may reach.
    #[must_use]
    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    /// Positions already committed to the sequence state.
    #[must_use]
    pub fn position(&self) -> usize {
        self.state.pos()
    }

    /// Forgets the conversation and the sequence state it corresponds to, so
    /// the next turn is templated (and prefilled) as a first turn. The
    /// weights and the device cache are untouched — this is `/clear`, not a
    /// reload.
    pub fn reset_conversation(&mut self) {
        self.chat.reset();
        self.state = self.model.new_state();
        self.last = TurnStats::default();
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// The three dimensions a saved session is only valid against.
    #[must_use]
    pub fn fingerprint(&self) -> Fingerprint {
        let cfg = self.model.config();
        Fingerprint {
            hidden_dim: cfg.hidden_dim,
            num_layers: cfg.num_layers,
            vocab_size: cfg.vocab_size,
        }
    }

    /// Everything needed to resume this conversation later with **zero**
    /// re-prefill: the turn history, the token ids, and [`InklingState`] —
    /// the KV cache, the four shortconv histories per layer, and the
    /// position, i.e. exactly what the prefill produced.
    ///
    /// Inkling is the model this feature exists for: its prefill is minutes
    /// cold, so its state is the thing worth writing to disk.
    #[must_use]
    pub fn to_session_file(&self) -> SessionFile {
        SessionFile {
            model: "inkling".to_string(),
            fingerprint: self.fingerprint(),
            kv_len: self.state.pos(),
            history: self.chat.history().to_vec(),
            token_ids: self.chat.token_ids().to_vec(),
            state: Some(self.state.to_bytes()),
        }
    }

    /// Installs a saved session, replacing whatever this one held.
    ///
    /// Returns how many positions were restored — all of them without a
    /// single forward pass, which is the whole point.
    ///
    /// The state is restored *into* the existing [`InklingState`], which is
    /// both the shape oracle (a blob of the wrong shape is refused, not
    /// half-installed) and what keeps a load from holding two KV caches at
    /// once.
    ///
    /// # Errors
    ///
    /// Returns an error if the file belongs to another model or checkpoint,
    /// if it carries no sequence state, or if the state does not match this
    /// model's shape. The session is left untouched in every case.
    pub fn load_session_file(&mut self, file: &SessionFile) -> io::Result<usize> {
        file.check("inkling", self.fingerprint())?;
        let blob = file.state.as_ref().ok_or_else(|| {
            io::Error::other("session file carries no Inkling sequence state (nothing to resume)")
        })?;
        self.state.restore_from_bytes(blob)?;
        if self.state.pos() != file.kv_len {
            return Err(io::Error::other(format!(
                "session file says {} positions, its state holds {}",
                file.kv_len,
                self.state.pos()
            )));
        }
        self.chat
            .restore(file.history.clone(), file.token_ids.clone());
        self.last = TurnStats::default();
        Ok(self.state.pos())
    }

    /// `(device cache budget, declared resident block, CPU-side f32)`, all
    /// in bytes — the three numbers that decide whether this model fits.
    #[must_use]
    pub fn footprint_bytes(&self) -> (usize, usize, usize) {
        (
            self.cache.budget_bytes(),
            self.model.resident_quant_bytes(),
            self.model.cpu_resident_f32_bytes(),
        )
    }

    /// Timings of the last completion.
    #[must_use]
    pub fn last_turn_stats(&self) -> TurnStats {
        self.last
    }

    /// Drops every GPU buffer this session's backend owns, by freeing the
    /// device cache's handles through it. Called before the session itself
    /// is dropped; dropping the backend would release them anyway, but
    /// doing it explicitly means a `/model` switch's RSS drop is visible
    /// before the next model starts allocating.
    pub fn shutdown(&mut self) {
        // Best-effort: a failed free at teardown is not worth a panic, and
        // dropping the backend right after releases the buffers regardless.
        drop(self.cache.free_all(&mut self.backend));
    }

    /// Generates greedy tokens from `prompt` until the `/tokens N` cap (if
    /// any), the context ceiling or an interrupt, calling `on_delta` with
    /// each newly decodable text fragment and `on_layer` as the forward pass
    /// walks the layers.
    ///
    /// Stateless: each call starts from a fresh sequence state, so a prompt
    /// never sees the previous one.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a weight read, dequantization or dispatch
    /// fails, or if the tokenizer produced an id outside the unpadded
    /// vocabulary.
    pub fn complete_streaming(
        &mut self,
        prompt: &str,
        on_delta: &mut dyn FnMut(&str),
        on_layer: &mut dyn FnMut(usize),
    ) -> io::Result<String> {
        let ids = self.chat.tokenizer().encode(prompt);
        if ids.is_empty() {
            return Err(io::Error::other("prompt encoded to zero tokens"));
        }
        let unpadded = self.model.config().unpadded_vocab_size;
        if !ids.iter().all(|&id| (id as usize) < unpadded) {
            return Err(io::Error::other(
                "encode() produced a padded-vocab id the model was never trained on",
            ));
        }

        // A completion is stateless: a fresh per-sequence state per prompt.
        // The device cache is *not* reset — it is the thing that keeps the
        // 4.19 GB resident block from being re-read every token.
        self.state = self.model.new_state();
        self.last = TurnStats::default();
        self.last_turn_was_chat = false;

        // A raw completion has no stop tokens at all (that is what makes it
        // raw), so what ends it is: the optional `/tokens N` cap, the GGUF's
        // context length, or Ctrl-C.
        let room = self.context_limit.saturating_sub(ids.len());
        if room == 0 {
            return Err(io::Error::other("context window full"));
        }
        let (budget, budget_stop) = if self.max_new_tokens == 0 || self.max_new_tokens > room {
            (room, StopReason::ContextFull)
        } else {
            (self.max_new_tokens, StopReason::MaxNewTokens)
        };
        self.raw_stop = budget_stop;

        let mut generated: Vec<u32> = Vec::new();
        let mut text = String::new();
        let mut input = ids.clone();
        for step in 0..budget {
            let started = Instant::now();
            let logits = {
                let mut progress = LayerProgress {
                    last_layer: i32::MIN,
                    sink: on_layer,
                };
                self.model
                    .forward_traced(
                        &mut self.backend,
                        &mut self.cache,
                        &mut self.state,
                        &input,
                        &mut progress,
                    )
                    .map_err(|e| io::Error::other(e.to_string()))?
            };
            let elapsed = started.elapsed();
            if step == 0 {
                self.last.prefill_tokens = ids.len();
                self.last.prefill = elapsed;
            } else {
                self.last.decode_tokens += 1;
                self.last.decode += elapsed;
            }

            let chosen = u32::try_from(inkwell_core::argmax(&logits)).map_err(io::Error::other)?;
            generated.push(chosen);
            // Decode the whole list and diff, same as `ChatSession` does: a
            // single id does not always map to independently decodable text
            // (multi-byte UTF-8, BPE merges).
            let decoded = self.chat.tokenizer().decode(&generated);
            if let Some(delta) = decoded.strip_prefix(&text) {
                on_delta(delta);
            }
            text = decoded;
            // Read after the token has landed, exactly as `ChatSession`
            // does: the prompt always reaches the state first.
            if self.interrupted() {
                self.raw_stop = StopReason::Interrupted;
                break;
            }
            input = vec![chosen];
        }

        Ok(text)
    }

    /// Runs one multi-turn chat exchange: templates `message` against the
    /// running conversation, decodes greedily until a turn-terminating
    /// control token or the per-turn token limit, and calls `on_delta` with
    /// each newly decodable fragment together with the block it belongs to
    /// (`Thinking` vs `Text`).
    ///
    /// Only the new turn is prefilled: [`InklingState`] carries the KV cache
    /// and the shortconv histories across calls, exactly as it does across
    /// decode steps, so there is no re-prefill of earlier turns.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a weight read, dequantization or dispatch
    /// fails, if the tokenizer produced an id outside the unpadded
    /// vocabulary, or if this session degraded to raw completion (no chat
    /// control tokens) — the caller should use
    /// [`Self::complete_streaming`] then.
    pub fn respond_streaming(
        &mut self,
        message: &str,
        on_delta: &mut dyn FnMut(Section, &str),
        on_layer: &mut dyn FnMut(usize),
    ) -> io::Result<String> {
        let Some(control) = self.control else {
            return Err(io::Error::other(
                "this GGUF has no Inkling chat control tokens",
            ));
        };
        self.last_turn_was_chat = true;
        let Self {
            model,
            backend,
            cache,
            state,
            chat,
            last,
            ..
        } = self;
        *last = TurnStats::default();

        let unpadded = model.config().unpadded_vocab_size;
        let mut first_step = true;
        let mut tracker = SectionTracker::new(control);

        let reply = chat.respond_streaming_tokens(
            message,
            |ids| {
                if !ids.iter().all(|&id| (id as usize) < unpadded) {
                    return Err(io::Error::other(
                        "encode() produced a padded-vocab id the model was never trained on",
                    ));
                }
                let started = Instant::now();
                let logits = {
                    let mut progress = LayerProgress {
                        last_layer: i32::MIN,
                        sink: on_layer,
                    };
                    model
                        .forward_traced(backend, cache, state, ids, &mut progress)
                        .map_err(|e| io::Error::other(e.to_string()))?
                };
                let elapsed = started.elapsed();
                // The first call carries the whole templated turn (prefill);
                // every later one carries a single token (decode).
                if first_step {
                    first_step = false;
                    last.prefill_tokens = ids.len();
                    last.prefill = elapsed;
                } else {
                    last.decode_tokens += 1;
                    last.decode += elapsed;
                }
                u32::try_from(inkwell_core::argmax(&logits)).map_err(io::Error::other)
            },
            |id, _text_so_far, delta| {
                // Section first: the marker token itself decodes to the empty
                // string, so the switch always lands before its text.
                tracker.observe(id);
                if !delta.is_empty() {
                    on_delta(tracker.section(), delta);
                }
            },
        )?;
        inkwell_telemetry::attrib::dump("turn");

        Ok(reply)
    }
}
