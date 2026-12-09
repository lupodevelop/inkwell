//! North-Mini's Cohere2 chat turn format, as an `inkwell_chat::ChatTemplate`.
//!
//! This is a hand-written translation of the turn shape produced by the GGUF's
//! `tokenizer.chat_template` Jinja metadata for a plain user/assistant
//! exchange; system prompts and tool calling are not covered.
//!
//! The control-token strings below must be registered as atomic tokens by the
//! tokenizer (via `tokenizer.ggml.token_type`); otherwise byte-level BPE
//! splits each one into several fragments and the model sees the wrong input.

use inkwell_chat::{ChatTemplate, Turn};

const START_OF_TURN: &str = "<|START_OF_TURN_TOKEN|>";
const END_OF_TURN: &str = "<|END_OF_TURN_TOKEN|>";
const USER_TOKEN: &str = "<|USER_TOKEN|>";
const CHATBOT_TOKEN: &str = "<|CHATBOT_TOKEN|>";
const START_THINKING: &str = "<|START_THINKING|>";
const END_THINKING: &str = "<|END_THINKING|>";

pub struct Cohere2ChatTemplate;

impl ChatTemplate for Cohere2ChatTemplate {
    fn wrap_turn(&self, history: &[Turn], user_message: &str) -> String {
        // `ChatSession::respond` stops at `END_OF_TURN` without feeding that
        // token into the KV cache, so the previous assistant turn is still
        // unclosed in the model's context; prepending it here delivers it
        // exactly once, in the right position.
        let close_previous_turn = if history.is_empty() { "" } else { END_OF_TURN };
        format!(
            "{close_previous_turn}{START_OF_TURN}{USER_TOKEN}{user_message}{END_OF_TURN}{START_OF_TURN}{CHATBOT_TOKEN}{START_THINKING}{END_THINKING}"
        )
    }

    fn stop_strings(&self) -> &[&str] {
        &[END_OF_TURN]
    }
}

#[cfg(test)]
mod tests {
    use super::{Cohere2ChatTemplate, END_OF_TURN};
    use inkwell_chat::{ChatTemplate, Role, Turn};

    #[test]
    fn first_turn_has_no_leading_close_marker() {
        let template = Cohere2ChatTemplate;
        let wrapped = template.wrap_turn(&[], "hi");
        assert!(
            !wrapped.starts_with(END_OF_TURN),
            "the very first turn must not close a nonexistent previous turn: {wrapped:?}"
        );
        assert_eq!(
            wrapped,
            "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>hi<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|><|END_THINKING|>"
        );
    }

    #[test]
    fn later_turns_close_the_previous_turn_first() {
        let template = Cohere2ChatTemplate;
        let history = [
            Turn {
                role: Role::User,
                text: "hi".to_string(),
            },
            Turn {
                role: Role::Assistant,
                text: "hello".to_string(),
            },
        ];
        let wrapped = template.wrap_turn(&history, "how are you");
        assert!(
            wrapped.starts_with(END_OF_TURN),
            "must close the previous (assistant) turn before opening a new one: {wrapped:?}"
        );
    }

    #[test]
    fn stop_string_is_the_end_of_turn_marker() {
        assert_eq!(Cohere2ChatTemplate.stop_strings(), [END_OF_TURN]);
    }
}
