//! Inkling-Small's role-token chat turn format, as an
//! [`inkwell_chat::ChatTemplate`], plus the control-token ids a caller needs
//! to drive and display one turn.
//!
//! Unlike North-Mini's, this is not guesswork: the GGUF carries a
//! `tokenizer.chat_template` Jinja program, and every string and every
//! ordering decision below is a hand translation of it. The parts that
//! matter, in the template's own terms:
//!
//! ```jinja
//! {%- macro emit_message(role, kind, content='', author_name='') -%}
//!   {{- role_token(role) -}}                      {# user -> <|message_user|>, assistant -> <|message_model|> #}
//!   {%- if kind == 'text' -%}{{- '<|content_text|>' -}}{{- content -}}
//!   {%- elif kind == 'thinking' -%}{{- '<|content_thinking|>' -}}{{- content -}}
//!   {%- endif -%}
//!   {{- '<|end_message|>' -}}
//! {%- endmacro -%}
//! ```
//!
//! plus, once, before the first non-system message, a mandatory
//! `Thinking effort level: <n>` system message (default effort `0.9`), an
//! `<|content_model_end_sampling|>` after each finished assistant turn, and
//! `<|message_model|>` as the generation prompt.
//!
//! Two consequences that are easy to get wrong:
//!
//! * There is **no** `<|begin_of_text|>` anywhere. The template never emits
//!   one and the GGUF says `tokenizer.ggml.add_bos_token = false`.
//! * `<|end_message|>` is **not** the end of a turn — it closes one *block*.
//!   A reasoning model emits `<|content_thinking|>…<|end_message|>` and then
//!   keeps going with `<|message_model|><|content_text|>…<|end_message|>`.
//!   The end of the turn is `<|content_model_end_sampling|>`, which is also
//!   what the GGUF declares as `eos_token_id` (200006). Stopping on
//!   `<|end_message|>` would cut the answer off after the reasoning.
//!
//! The control-token strings must be registered as atomic tokens by the
//! tokenizer (via `tokenizer.ggml.token_type`); otherwise byte-level BPE
//! splits each one into several fragments and the model sees the wrong
//! input. [`InklingControlTokens::from_tokenizer`] is the check.

use inkwell_chat::{ChatTemplate, Turn};
use inkwell_core::Tokenizer;

const MESSAGE_SYSTEM: &str = "<|message_system|>";
const MESSAGE_USER: &str = "<|message_user|>";
const MESSAGE_MODEL: &str = "<|message_model|>";
const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
const END_MESSAGE: &str = "<|end_message|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";
const ENDOFTEXT: &str = "<|endoftext|>";

/// The template's own default when the caller passes no `reasoning_effort`
/// (`{%- set effort_value = reasoning_effort if … else 0.9 -%}`), rendered
/// the way its `reasoning_effort_text` macro renders `0.9`.
const DEFAULT_THINKING_EFFORT: &str = "0.9";

/// Inkling's user/model turn format. System prompts beyond the mandatory
/// thinking-effort one, tool calls and media blocks are not covered.
pub struct InklingChatTemplate;

impl ChatTemplate for InklingChatTemplate {
    fn wrap_turn(&self, history: &[Turn], user_message: &str) -> String {
        // `ChatSession::respond` stops at the end-of-sampling token without
        // feeding it into the KV cache, so the previous model turn is still
        // unclosed in the model's context; prepending it here delivers it
        // exactly once, in the right position. The very first turn instead
        // opens with the thinking-effort system message, which the template
        // emits once, before the first non-system message.
        let opening = if history.is_empty() {
            format!(
                "{MESSAGE_SYSTEM}{CONTENT_TEXT}Thinking effort level: {DEFAULT_THINKING_EFFORT}{END_MESSAGE}"
            )
        } else {
            END_SAMPLING.to_string()
        };
        format!("{opening}{MESSAGE_USER}{CONTENT_TEXT}{user_message}{END_MESSAGE}{MESSAGE_MODEL}")
    }

    fn stop_strings(&self) -> &[&str] {
        // NOT `<|end_message|>`: see this module's header — that one only
        // closes a block, and the thinking block comes first.
        &[END_SAMPLING, ENDOFTEXT]
    }
}

/// The ids [`InklingChatTemplate`] and a turn display need, resolved once
/// against a loaded tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingControlTokens {
    pub message_system: u32,
    pub message_user: u32,
    pub message_model: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub end_message: u32,
    pub end_sampling: u32,
    pub endoftext: u32,
}

/// The id of `text` if the tokenizer encodes it as exactly one token.
fn single_id<T: Tokenizer + ?Sized>(tokenizer: &T, text: &str) -> Option<u32> {
    match tokenizer.encode(text).as_slice() {
        [id] => Some(*id),
        _ => None,
    }
}

impl InklingControlTokens {
    /// Resolves every control token the chat path needs, or `None` if any
    /// one of them is missing or splits into several tokens — in which case
    /// the caller must fall back to raw completion rather than send the
    /// model a mangled prompt.
    #[must_use]
    pub fn from_tokenizer<T: Tokenizer + ?Sized>(tokenizer: &T) -> Option<Self> {
        Some(Self {
            message_system: single_id(tokenizer, MESSAGE_SYSTEM)?,
            message_user: single_id(tokenizer, MESSAGE_USER)?,
            message_model: single_id(tokenizer, MESSAGE_MODEL)?,
            content_text: single_id(tokenizer, CONTENT_TEXT)?,
            content_thinking: single_id(tokenizer, CONTENT_THINKING)?,
            end_message: single_id(tokenizer, END_MESSAGE)?,
            end_sampling: single_id(tokenizer, END_SAMPLING)?,
            endoftext: single_id(tokenizer, ENDOFTEXT)?,
        })
    }

    /// Whether `id` ends the model's turn. Compared against the raw greedy
    /// argmax id, before any detokenization.
    #[must_use]
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end_sampling || id == self.endoftext
    }
}

/// Which block of a model turn the text arriving now belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    /// Before any content marker, or between two blocks. No text is
    /// expected here; anything that shows up is unstructured output.
    Between,
    /// Inside `<|content_thinking|>` — reasoning, to be shown as such.
    Thinking,
    /// Inside `<|content_text|>` — the answer.
    Text,
}

/// Tracks which block the model is currently emitting, by watching the raw
/// generated ids. The markers themselves decode to the empty string, so
/// this cannot be done on the text stream.
#[derive(Debug, Clone, Copy)]
pub struct SectionTracker {
    tokens: InklingControlTokens,
    current: Section,
}

impl SectionTracker {
    #[must_use]
    pub fn new(tokens: InklingControlTokens) -> Self {
        Self {
            tokens,
            current: Section::Between,
        }
    }

    /// Feeds one generated token id. Returns the new section when this token
    /// changed it, `None` otherwise.
    pub fn observe(&mut self, id: u32) -> Option<Section> {
        let next = if id == self.tokens.content_thinking {
            Section::Thinking
        } else if id == self.tokens.content_text {
            Section::Text
        } else if id == self.tokens.end_message {
            Section::Between
        } else {
            return None;
        };
        let previous = std::mem::replace(&mut self.current, next);
        (previous != next).then_some(next)
    }

    #[must_use]
    pub fn section(&self) -> Section {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::{
        END_SAMPLING, ENDOFTEXT, InklingChatTemplate, InklingControlTokens, Section, SectionTracker,
    };
    use inkwell_chat::{ChatTemplate, Role, Turn};
    use inkwell_core::Tokenizer;

    /// The real ids from `Inkling-Small-UD-IQ1_S`'s
    /// `tokenizer.ggml.tokens`, so the golden test below asserts the ids the
    /// model actually sees without needing the 70 GB of weights. Plain text
    /// gets a synthetic per-word id well below the control-token range.
    struct FixtureTokenizer;

    fn control_id(text: &str) -> Option<u32> {
        Some(match text {
            "<|endoftext|>" => 199_999,
            "<|message_user|>" => 200_000,
            "<|message_model|>" => 200_001,
            "<|message_system|>" => 200_002,
            "<|content_text|>" => 200_004,
            "<|content_model_end_sampling|>" => 200_006,
            "<|content_thinking|>" => 200_008,
            "<|end_message|>" => 200_010,
            _ => return None,
        })
    }

    impl Tokenizer for FixtureTokenizer {
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut ids = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if let Some(start) = rest.find("<|") {
                    if start > 0 {
                        ids.extend(word_ids(&rest[..start]));
                    }
                    let end = rest[start..].find("|>").map(|e| start + e + 2);
                    if let Some((id, end)) =
                        end.and_then(|end| control_id(&rest[start..end]).map(|id| (id, end)))
                    {
                        ids.push(id);
                        rest = &rest[end..];
                    } else {
                        ids.extend(word_ids(&rest[start..]));
                        break;
                    }
                } else {
                    ids.extend(word_ids(rest));
                    break;
                }
            }
            ids
        }

        fn decode(&self, ids: &[u32]) -> String {
            // Matches `BpeTokenizer`: control tokens decode to nothing.
            ids.iter()
                .filter(|id| **id < 199_999)
                .map(|id| format!("w{id}"))
                .collect::<Vec<_>>()
                .join(" ")
        }

        fn vocab_size(&self) -> usize {
            201_024
        }
    }

    fn word_ids(text: &str) -> Vec<u32> {
        text.split_whitespace()
            .map(|w| u32::try_from(w.len()).unwrap_or(0) + 10)
            .collect()
    }

    fn tokens() -> InklingControlTokens {
        InklingControlTokens::from_tokenizer(&FixtureTokenizer)
            .expect("fixture registers every control token as one id")
    }

    #[test]
    fn first_turn_opens_with_the_thinking_effort_system_message_and_no_bos() {
        let wrapped = InklingChatTemplate.wrap_turn(&[], "ciao");
        assert_eq!(
            wrapped,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>ciao<|end_message|><|message_model|>"
        );
        assert!(
            !wrapped.contains("<|begin_of_text|>"),
            "the GGUF template emits no BOS and add_bos_token is false: {wrapped:?}"
        );
    }

    #[test]
    fn later_turns_close_the_previous_model_turn_and_do_not_repeat_the_system_message() {
        let history = [
            Turn {
                role: Role::User,
                text: "ciao".to_string(),
            },
            Turn {
                role: Role::Assistant,
                text: "salve".to_string(),
            },
        ];
        let wrapped = InklingChatTemplate.wrap_turn(&history, "come stai");
        assert_eq!(
            wrapped,
            "<|content_model_end_sampling|><|message_user|><|content_text|>come stai\
             <|end_message|><|message_model|>"
        );
    }

    #[test]
    fn two_turn_conversation_encodes_to_the_expected_ids() {
        let template = InklingChatTemplate;
        let first = FixtureTokenizer.encode(&template.wrap_turn(&[], "ciao"));
        assert_eq!(
            first,
            vec![
                200_002, 200_004, 18, 16, 16,
                13,      // system, text, "Thinking effort level: 0.9"
                200_010, // end_message
                200_000, 200_004, 14, // user, text, "ciao"
                200_010, 200_001, // end_message, generation prompt
            ]
        );
        let history = [
            Turn {
                role: Role::User,
                text: "ciao".to_string(),
            },
            Turn {
                role: Role::Assistant,
                text: "salve".to_string(),
            },
        ];
        let second = FixtureTokenizer.encode(&template.wrap_turn(&history, "ok"));
        assert_eq!(
            second,
            vec![200_006, 200_000, 200_004, 12, 200_010, 200_001],
            "turn 2 closes the model turn, never re-emits the system message"
        );
    }

    #[test]
    fn stop_strings_are_end_of_sampling_and_endoftext_but_never_end_message() {
        let stops = InklingChatTemplate.stop_strings();
        assert_eq!(stops, [END_SAMPLING, ENDOFTEXT]);
        assert!(
            !stops.contains(&"<|end_message|>"),
            "end_message only closes a block; stopping there truncates after the reasoning"
        );
    }

    #[test]
    fn every_control_token_resolves_to_a_single_id() {
        let t = tokens();
        assert_eq!(t.content_thinking, 200_008);
        assert_eq!(t.content_text, 200_004);
        assert_eq!(t.end_message, 200_010);
        assert_eq!(t.end_sampling, 200_006);
        assert_eq!(t.endoftext, 199_999);
    }

    #[test]
    fn missing_control_tokens_fail_soft_to_none() {
        struct PlainTokenizer;
        impl Tokenizer for PlainTokenizer {
            fn encode(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn decode(&self, _ids: &[u32]) -> String {
                String::new()
            }
            fn vocab_size(&self) -> usize {
                256
            }
        }
        assert!(
            InklingControlTokens::from_tokenizer(&PlainTokenizer).is_none(),
            "a tokenizer that splits the markers must not be used for chat"
        );
    }

    #[test]
    fn is_stop_matches_only_the_turn_terminators() {
        let t = tokens();
        assert!(t.is_stop(t.end_sampling));
        assert!(t.is_stop(t.endoftext));
        assert!(!t.is_stop(t.end_message), "end_message is a block boundary");
        assert!(!t.is_stop(t.content_text));
        assert!(!t.is_stop(42));
    }

    #[test]
    fn section_tracker_follows_a_real_thinking_then_answer_turn() {
        let t = tokens();
        let mut tracker = SectionTracker::new(t);
        assert_eq!(tracker.section(), Section::Between);

        assert_eq!(tracker.observe(t.content_thinking), Some(Section::Thinking));
        assert_eq!(tracker.observe(42), None, "plain text never switches");
        assert_eq!(tracker.section(), Section::Thinking);

        assert_eq!(tracker.observe(t.end_message), Some(Section::Between));
        assert_eq!(
            tracker.observe(t.message_model),
            None,
            "the role marker between blocks is not a section change"
        );
        assert_eq!(tracker.observe(t.content_text), Some(Section::Text));
        assert_eq!(tracker.observe(7), None);
        assert_eq!(tracker.section(), Section::Text);
    }

    #[test]
    fn section_tracker_reports_a_change_only_once() {
        let t = tokens();
        let mut tracker = SectionTracker::new(t);
        assert_eq!(tracker.observe(t.content_text), Some(Section::Text));
        assert_eq!(
            tracker.observe(t.content_text),
            None,
            "re-entering the same section is not a change"
        );
    }
}
