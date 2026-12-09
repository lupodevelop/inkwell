//! Model-agnostic multi-turn chat session driver: turn history, prompt
//! templating and stop-token handling.
//!
//! Generation itself varies too much between architectures to abstract
//! here, so [`ChatSession::respond`] takes a closure that runs one
//! embed/forward/logits/sample step and returns the chosen token id. The
//! caller keeps ownership of the model, backend and caches.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

use inkwell_core::Tokenizer;

/// Why a turn stopped generating. A turn always ends for exactly one of
/// these reasons, and all four end it the *same way*: the reply is recorded
/// in the history, so the next turn's [`ChatTemplate::wrap_turn`] closes the
/// model block exactly once. An interrupt is an early stop, nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StopReason {
    /// The model emitted one of the template's stop tokens.
    #[default]
    StopToken,
    /// The optional per-turn cap (`ChatSession::set_max_new_tokens`) was hit.
    MaxNewTokens,
    /// The context/KV ceiling (`ChatSession::set_context_limit`) was hit —
    /// the physical end of what the caller's cache can hold.
    ContextFull,
    /// The caller's interrupt flag was set while the turn was generating.
    Interrupted,
}

/// Who said a turn. Used only for formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub role: Role,
    pub text: String,
}

/// Formats one new user turn against the conversation so far into the
/// literal text a model's tokenizer should encode next, and declares which
/// literal strings mean "the model is done generating this turn".
pub trait ChatTemplate {
    fn wrap_turn(&self, history: &[Turn], user_message: &str) -> String;

    /// Literal strings that end a turn. Each is encoded once at
    /// [`ChatSession::new`], so a stop string must encode to a single
    /// token; multi-token stop strings are not matched.
    fn stop_strings(&self) -> &[&str];
}

/// Passes the message through unchanged, with no stop tokens. The default
/// for models without a chat template.
pub struct RawChatTemplate;

impl ChatTemplate for RawChatTemplate {
    fn wrap_turn(&self, _history: &[Turn], user_message: &str) -> String {
        user_message.to_string()
    }

    fn stop_strings(&self) -> &[&str] {
        &[]
    }
}

/// Drives one conversation: owns the tokenizer, turn history and the
/// running token-id sequence. The model, backend and caches stay with the
/// caller and are reached only through the `decode_step` closure.
pub struct ChatSession<Tok: Tokenizer, T: ChatTemplate> {
    tokenizer: Tok,
    template: T,
    history: Vec<Turn>,
    token_ids: Vec<u32>,
    stop_token_ids: Vec<u32>,
    /// Optional per-turn generation cap. `0` means *no cap*: a turn then
    /// ends at a stop token, at [`Self::context_limit`], or when the
    /// interrupt flag is set — never at an arbitrary round number.
    max_new_tokens: usize,
    /// Hard ceiling on total token ids in this conversation, i.e. the
    /// caller's KV capacity. `0` means the caller has no fixed ceiling.
    context_limit: usize,
    /// Set from outside the decode loop (a signal handler, another thread)
    /// to end the current turn early. Read once per generated token.
    interrupt: Option<&'static AtomicBool>,
    last_stop: StopReason,
    /// Length of `tokenizer.encode("")`, i.e. how many BOS ids the
    /// tokenizer prepends unconditionally. BOS must appear exactly once
    /// per session, so turns after the first strip this many leading ids.
    bos_len: usize,
}

impl<Tok: Tokenizer, T: ChatTemplate> ChatSession<Tok, T> {
    #[must_use]
    pub fn new(tokenizer: Tok, template: T, max_new_tokens: usize) -> Self {
        let stop_token_ids = template
            .stop_strings()
            .iter()
            .filter_map(|s| tokenizer.encode(s).last().copied())
            .collect();
        let bos_len = tokenizer.encode("").len();
        Self {
            tokenizer,
            template,
            history: Vec::new(),
            token_ids: Vec::new(),
            stop_token_ids,
            max_new_tokens,
            context_limit: 0,
            interrupt: None,
            last_stop: StopReason::default(),
            bos_len,
        }
    }

    #[must_use]
    pub fn history(&self) -> &[Turn] {
        &self.history
    }

    /// The tokenizer this session encodes with. Sessions that also run a
    /// non-chat (raw completion) path need it, and moving it in here is
    /// what makes the chat path own the BOS/stop bookkeeping.
    #[must_use]
    pub fn tokenizer(&self) -> &Tok {
        &self.tokenizer
    }

    /// Forgets the conversation: no history, no token ids, so the next
    /// turn is templated as a first turn (BOS included again). The
    /// tokenizer, template and limits are unchanged. The caller's KV cache
    /// holds the ids this drops, so it has to be cleared in the same
    /// breath.
    pub fn reset(&mut self) {
        self.history.clear();
        self.token_ids.clear();
    }

    /// Reinstates a conversation saved earlier: the turn history and the
    /// running token-id sequence, both *replaced* rather than appended to, so
    /// a load never leaves two conversations in one session.
    ///
    /// The next turn is then templated as a continuation — the template sees
    /// a non-empty history, so it closes the previous model block exactly
    /// once and BOS is not re-inserted — which is what makes a resumed
    /// session indistinguishable from one that never stopped.
    ///
    /// The caller is responsible for installing the matching model state (KV
    /// cache and friends) in the same breath: this restores the *bookkeeping*,
    /// and bookkeeping that disagrees with the cache is the one way a resumed
    /// session goes quietly wrong.
    pub fn restore(&mut self, history: Vec<Turn>, token_ids: Vec<u32>) {
        self.history = history;
        self.token_ids = token_ids;
    }

    /// Changes the optional per-turn generation cap for the turns after this
    /// one. `0` removes the cap: generation then runs to a stop token, to
    /// the context limit, or to an interrupt.
    pub fn set_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.max_new_tokens = max_new_tokens;
    }

    /// Declares how many token ids the caller's KV cache can hold in total.
    /// This is a *physical* bound, not a preference: a turn stops rather
    /// than write past it, and a turn that cannot start at all is an error
    /// (see [`Self::respond_streaming_tokens`]). `0` means unbounded.
    pub fn set_context_limit(&mut self, context_limit: usize) {
        self.context_limit = context_limit;
    }

    /// Installs the flag that ends a turn early. Read once per generated
    /// token with [`Ordering::Relaxed`], so it is safe to set from a signal
    /// handler. The session never clears it — the caller resets it before
    /// each turn, which is where "this turn was interrupted" is decided.
    pub fn set_interrupt(&mut self, flag: &'static AtomicBool) {
        self.interrupt = Some(flag);
    }

    /// Why the last turn stopped.
    #[must_use]
    pub fn last_stop_reason(&self) -> StopReason {
        self.last_stop
    }

    /// How many more tokens this turn may generate before hitting the
    /// context limit, or `None` when there is no limit.
    fn context_headroom(&self, turn_ids: usize) -> Option<usize> {
        (self.context_limit > 0).then(|| {
            self.context_limit
                .saturating_sub(self.token_ids.len() + turn_ids)
        })
    }

    /// Every token id seen so far, in order. Matches what the caller's KV
    /// cache holds once it has processed every `decode_step` call.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Same as [`Self::respond_streaming`], but with a no-op `on_token`
    /// callback — for callers that only want the final assembled reply.
    ///
    /// # Errors
    ///
    /// Returns whatever `decode_step` returns on failure.
    pub fn respond<F>(&mut self, user_message: &str, decode_step: F) -> io::Result<String>
    where
        F: FnMut(&[u32]) -> io::Result<u32>,
    {
        self.respond_streaming(user_message, decode_step, |_text_so_far, _delta| {})
    }

    /// Formats `user_message` with the session's [`ChatTemplate`] and
    /// generates a reply, calling `decode_step` first with the whole
    /// tokenized turn and then once per generated token, until a stop
    /// token or `max_new_tokens`. `decode_step` runs one
    /// embed/forward/logits/sample cycle against the caller's KV cache and
    /// returns the next token id.
    ///
    /// `on_token` receives the reply decoded so far and the text appended
    /// since the previous call. The delta is computed by decoding the whole
    /// id list each step and diffing, because a single id does not always
    /// map to independently decodable text (multi-byte UTF-8, BPE merges).
    ///
    /// # Errors
    ///
    /// Returns whatever `decode_step` returns on failure.
    pub fn respond_streaming<F, S>(
        &mut self,
        user_message: &str,
        decode_step: F,
        mut on_token: S,
    ) -> io::Result<String>
    where
        F: FnMut(&[u32]) -> io::Result<u32>,
        S: FnMut(&str, &str),
    {
        self.respond_streaming_tokens(user_message, decode_step, |_id, text, delta| {
            on_token(text, delta);
        })
    }

    /// Same as [`Self::respond_streaming`], but `on_token` also receives the
    /// raw token id that produced the delta.
    ///
    /// Models whose turn format carries structure in *control* tokens
    /// (section markers, role markers) need the id: those tokens decode to
    /// the empty string, so the text stream alone cannot say which section
    /// the following text belongs to.
    ///
    /// # Errors
    ///
    /// Returns whatever `decode_step` returns on failure.
    pub fn respond_streaming_tokens<F, S>(
        &mut self,
        user_message: &str,
        mut decode_step: F,
        mut on_token: S,
    ) -> io::Result<String>
    where
        F: FnMut(&[u32]) -> io::Result<u32>,
        S: FnMut(u32, &str, &str),
    {
        let wrapped = self.template.wrap_turn(&self.history, user_message);
        let mut new_ids = self.tokenizer.encode(&wrapped);
        if !self.history.is_empty() && new_ids.len() > self.bos_len {
            new_ids.drain(0..self.bos_len);
        }
        // Refuse before touching the history: a turn whose *prompt* alone
        // does not fit would desynchronise the history from the KV cache.
        let headroom = self.context_headroom(new_ids.len());
        if headroom == Some(0) {
            self.last_stop = StopReason::ContextFull;
            return Err(io::Error::other("context window full"));
        }
        self.history.push(Turn {
            role: Role::User,
            text: user_message.to_string(),
        });
        self.token_ids.extend_from_slice(&new_ids);

        let mut generated_ids = Vec::new();
        let mut reply = String::new();
        let mut step_input = new_ids;
        // Every exit below is a `break`, never a `return`: whatever was
        // generated is recorded as the assistant turn, so the template
        // closes the model block exactly once on the next turn. An
        // interrupt takes the same path as a stop token.
        self.last_stop = StopReason::StopToken;
        loop {
            let next_id = decode_step(&step_input)?;
            if self.stop_token_ids.contains(&next_id) {
                break;
            }
            generated_ids.push(next_id);
            self.token_ids.push(next_id);
            let decoded_so_far = self.tokenizer.decode(&generated_ids);
            if let Some(delta) = decoded_so_far.strip_prefix(&reply) {
                on_token(next_id, &decoded_so_far, delta);
            }
            reply = decoded_so_far;
            if self.max_new_tokens > 0 && generated_ids.len() >= self.max_new_tokens {
                self.last_stop = StopReason::MaxNewTokens;
                break;
            }
            if headroom.is_some_and(|room| generated_ids.len() >= room) {
                self.last_stop = StopReason::ContextFull;
                break;
            }
            // Checked after a token has landed, never before the first
            // `decode_step`: the prompt must always reach the KV cache, or
            // the history and the cache disagree from here on.
            if self
                .interrupt
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                self.last_stop = StopReason::Interrupted;
                break;
            }
            step_input = vec![next_id];
        }

        self.history.push(Turn {
            role: Role::Assistant,
            text: reply.clone(),
        });
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::{ChatSession, ChatTemplate, RawChatTemplate, Role, StopReason, Turn};
    use inkwell_core::Tokenizer;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Trivial word-splitting tokenizer, real enough to exercise BOS/stop
    /// handling without needing `inkwell-tokenizer-bpe`/a real GGUF. Token
    /// `0` is BOS (always prepended), `1` is a fixed "STOP" marker for the
    /// stop-string test, everything else is a synthetic id derived from the
    /// word's length so encode/decode round-trip deterministically enough
    /// for these tests (decode is never asserted byte-exact here, only
    /// which ids were produced/consumed).
    struct FakeTokenizer;

    impl Tokenizer for FakeTokenizer {
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut ids = vec![0u32];
            if text == "STOP" {
                ids.push(1);
                return ids;
            }
            ids.extend(
                text.split_whitespace()
                    .map(|w| u32::try_from(w.len()).unwrap_or(u32::MAX) + 10),
            );
            ids
        }

        fn decode(&self, ids: &[u32]) -> String {
            ids.iter()
                .map(|id| format!("w{id}"))
                .collect::<Vec<_>>()
                .join(" ")
        }

        fn vocab_size(&self) -> usize {
            256
        }
    }

    struct StopTemplate;

    impl ChatTemplate for StopTemplate {
        fn wrap_turn(&self, _history: &[Turn], user_message: &str) -> String {
            format!("U:{user_message}")
        }

        fn stop_strings(&self) -> &[&str] {
            &["STOP"]
        }
    }

    #[test]
    fn formats_the_turn_via_the_template() {
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 10);
        let mut seen_first_step = None;
        session
            .respond("hi", |ids| {
                if seen_first_step.is_none() {
                    seen_first_step = Some(ids.to_vec());
                }
                Ok(1) // immediate stop
            })
            .expect("respond should succeed");
        // "U:hi" tokenizes as [0 (bos), 12 ("U:hi" has len 4? no - split_whitespace
        // gives one word "U:hi", len 4 -> id 14]; first turn keeps BOS.
        assert_eq!(seen_first_step.unwrap(), vec![0, 14]);
    }

    #[test]
    fn stops_on_stop_token_without_including_it_in_the_reply() {
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 10);
        let mut calls = 0;
        let reply = session
            .respond("hi", |_ids| {
                calls += 1;
                if calls == 1 {
                    Ok(42) // one real generated token
                } else {
                    Ok(1) // STOP marker
                }
            })
            .expect("respond should succeed");
        assert_eq!(reply, "w42");
        assert_eq!(
            calls, 2,
            "must stop right after the stop token, not loop forever"
        );
        assert_eq!(
            session.token_ids().last().copied(),
            Some(42),
            "the stop token itself must never be appended to token_ids"
        );
    }

    #[test]
    fn reset_forgets_the_conversation_so_the_next_turn_is_a_first_turn() {
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 10);
        session.respond("hi", |_ids| Ok(1)).expect("first turn");
        assert_eq!(session.history().len(), 2, "user + assistant");
        assert!(!session.token_ids().is_empty());

        session.reset();
        assert!(session.history().is_empty());
        assert!(session.token_ids().is_empty());

        // A second turn after the reset is templated as a first turn: BOS
        // is kept rather than stripped as a repeat.
        let mut first_step = None;
        session
            .respond("hi", |ids| {
                if first_step.is_none() {
                    first_step = Some(ids.to_vec());
                }
                Ok(1)
            })
            .expect("turn after reset");
        assert_eq!(first_step.unwrap(), vec![0, 14]);
    }

    #[test]
    fn set_max_new_tokens_applies_to_the_next_turn() {
        let mut session = ChatSession::new(FakeTokenizer, RawChatTemplate, 3);
        session.set_max_new_tokens(1);
        let mut calls = 0;
        session
            .respond("hi", |_ids| {
                calls += 1;
                Ok(99)
            })
            .expect("respond should succeed");
        assert_eq!(calls, 1);
    }

    #[test]
    fn stops_on_max_new_tokens_when_no_stop_token_appears() {
        let mut session = ChatSession::new(FakeTokenizer, RawChatTemplate, 3);
        let mut calls = 0;
        let reply = session
            .respond("hi", |_ids| {
                calls += 1;
                Ok(99) // never the stop id
            })
            .expect("respond should succeed");
        assert_eq!(calls, 3, "must stop exactly at max_new_tokens");
        assert_eq!(reply, "w99 w99 w99");
    }

    #[test]
    fn zero_max_new_tokens_means_no_cap_and_only_the_stop_token_ends_the_turn() {
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 0);
        let mut calls = 0;
        let reply = session
            .respond("hi", |_ids| {
                calls += 1;
                if calls < 50 { Ok(42) } else { Ok(1) }
            })
            .expect("respond should succeed");
        assert_eq!(calls, 50, "no cap: only the stop token stops it");
        assert_eq!(session.last_stop_reason(), StopReason::StopToken);
        assert_eq!(reply.split_whitespace().count(), 49);
    }

    #[test]
    fn the_interrupt_flag_ends_the_turn_and_still_records_the_partial_reply() {
        static FLAG: AtomicBool = AtomicBool::new(false);
        FLAG.store(false, Ordering::Relaxed);

        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 0);
        session.set_interrupt(&FLAG);
        let mut calls = 0;
        let reply = session
            .respond("hi", |_ids| {
                calls += 1;
                // Something outside the loop (a signal handler, in the REPL)
                // sets the flag while the third token is being produced.
                if calls == 3 {
                    FLAG.store(true, Ordering::Relaxed);
                }
                Ok(42)
            })
            .expect("an interrupt is an early stop, not an error");
        assert_eq!(
            calls, 3,
            "the flag is seen right after the token it lands on"
        );
        assert_eq!(session.last_stop_reason(), StopReason::Interrupted);
        assert_eq!(reply, "w42 w42 w42");
        // The turn is closed like any other: the next `wrap_turn` sees a
        // non-empty history and emits the template's close-out exactly once.
        assert_eq!(session.history().len(), 2);
        assert_eq!(session.history()[1].role, Role::Assistant);
        assert_eq!(session.history()[1].text, "w42 w42 w42");
        FLAG.store(false, Ordering::Relaxed);
    }

    #[test]
    fn an_interrupt_set_before_the_turn_still_runs_the_prefill() {
        static FLAG: AtomicBool = AtomicBool::new(true);
        FLAG.store(true, Ordering::Relaxed);

        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 0);
        session.set_interrupt(&FLAG);
        let mut calls = 0;
        session
            .respond("hi", |_ids| {
                calls += 1;
                Ok(42)
            })
            .expect("respond should succeed");
        assert_eq!(
            calls, 1,
            "the prompt must always reach the KV cache, or history and cache desync"
        );
        assert_eq!(session.last_stop_reason(), StopReason::Interrupted);
        FLAG.store(false, Ordering::Relaxed);
    }

    #[test]
    fn the_context_limit_stops_the_turn_at_the_physical_ceiling() {
        // Limit 6, prompt encodes to 2 ids ([bos, word]) → 4 tokens of room.
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 0);
        session.set_context_limit(6);
        let mut calls = 0;
        session
            .respond("hi", |_ids| {
                calls += 1;
                Ok(42)
            })
            .expect("respond should succeed");
        assert_eq!(calls, 4);
        assert_eq!(session.last_stop_reason(), StopReason::ContextFull);
        assert_eq!(session.token_ids().len(), 6);
    }

    #[test]
    fn a_turn_whose_prompt_does_not_fit_is_an_error_and_leaves_the_history_alone() {
        let mut session = ChatSession::new(FakeTokenizer, StopTemplate, 0);
        session.set_context_limit(2); // exactly the prompt, no room to reply
        let error = session
            .respond("hi", |_ids| panic!("must not run a forward pass"))
            .expect_err("a full context is an error, not a silent empty turn");
        assert!(error.to_string().contains("context window full"));
        assert!(session.history().is_empty());
        assert!(session.token_ids().is_empty());
    }

    #[test]
    fn restore_makes_the_next_turn_a_continuation_not_a_first_turn() {
        // Session A runs one turn; its bookkeeping is saved.
        let mut a = ChatSession::new(FakeTokenizer, RawChatTemplate, 1);
        a.respond("first", |_ids| Ok(99)).expect("first turn");
        let saved_history = a.history().to_vec();
        let saved_ids = a.token_ids().to_vec();

        // Session B is brand new and takes A's place.
        let mut b = ChatSession::new(FakeTokenizer, RawChatTemplate, 1);
        b.restore(saved_history.clone(), saved_ids.clone());
        assert_eq!(b.history().len(), saved_history.len());
        assert_eq!(b.token_ids(), saved_ids.as_slice());

        let mut first_step = None;
        b.respond("second", |ids| {
            if first_step.is_none() {
                first_step = Some(ids.to_vec());
            }
            Ok(99)
        })
        .expect("turn after restore");
        // BOS stripped, exactly as in the session that never stopped: only
        // the new turn's own ids reach the model — zero re-prefill.
        assert_eq!(first_step.unwrap(), vec![16]);
        assert_eq!(b.history().len(), 4);
    }

    #[test]
    fn restore_replaces_the_conversation_rather_than_appending_to_it() {
        let mut session = ChatSession::new(FakeTokenizer, RawChatTemplate, 1);
        session.respond("first", |_ids| Ok(99)).expect("first turn");
        let ids_after_one_turn = session.token_ids().to_vec();

        session.respond("second", |_ids| Ok(99)).expect("second");
        assert!(session.token_ids().len() > ids_after_one_turn.len());

        // Loading the one-turn snapshot back rewinds the session exactly.
        session.restore(
            vec![Turn {
                role: Role::User,
                text: "first".to_string(),
            }],
            ids_after_one_turn.clone(),
        );
        assert_eq!(session.token_ids(), ids_after_one_turn.as_slice());
        assert_eq!(session.history().len(), 1);
    }

    #[test]
    fn second_turn_does_not_reinsert_bos_and_history_grows() {
        let mut session = ChatSession::new(FakeTokenizer, RawChatTemplate, 1);
        session
            .respond("first", |_ids| Ok(99))
            .expect("first respond should succeed");
        let mut second_step_input = None;
        session
            .respond("second", |ids| {
                if second_step_input.is_none() {
                    second_step_input = Some(ids.to_vec());
                }
                Ok(99)
            })
            .expect("second respond should succeed");
        // "second" -> encode gives [0(bos), 16]; history is non-empty now,
        // so the leading bos_len=1 ids must be stripped before decode_step.
        assert_eq!(second_step_input.unwrap(), vec![16]);
        assert_eq!(
            session.history().len(),
            4,
            "2 user + 2 assistant turns recorded"
        );
        assert_eq!(session.history()[0].role, Role::User);
        assert_eq!(session.history()[1].role, Role::Assistant);
    }
}
