//! Byte-level BPE [`Tokenizer`] built from a GGUF file's own
//! `tokenizer.ggml.*` metadata: no `tokenizer.json`, no download. Works for
//! any model declaring `tokenizer.ggml.model = "gpt2"`, llama.cpp's label
//! for byte-level BPE.
//!
//! The merge algorithm itself comes from the `tokenizers` crate.
//!
//! # Known gap
//!
//! `tokenizer.ggml.pre` selects a model-family pre-tokenization regex in
//! llama.cpp (`LLAMA_VOCAB_PRE_TYPE_*` in `llama-vocab.cpp`). Only the
//! `tiny_aya`/`cohere2moe` family is implemented; every other value falls
//! back to the standard GPT-2 byte-level regex. Ordinary text tokenizes the
//! same either way, but numbers and unusual whitespace may split
//! differently from llama.cpp.
//!
//! Inkling-Small declares `pre = "inkling"` and lands in that fallback. The
//! value is not in the vendored llama.cpp checkout either (`grep -r inkling
//! references/llama.cpp/src` is empty), so there is no upstream regex to
//! port yet — which is exactly why
//! `roundtrips_ascii_through_the_real_inkling_vocab` pins prose only, and
//! records the ids it gets rather than claiming they match llama.cpp.

use ahash::AHashMap;
use inkwell_core::Tokenizer;
use inkwell_gguf::{GgufFile, GgufValue};
use thiserror::Error;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper,
    PreTokenizerWrapper, SplitDelimiterBehavior, TokenizerImpl,
};

#[derive(Debug, Error)]
pub enum BpeTokenizerError {
    #[error("missing gguf metadata key: {0}")]
    MissingMetadata(String),
    #[error("tokenizer.ggml.model = {0:?}, only \"gpt2\" (byte-level BPE) is supported")]
    UnsupportedModel(String),
    #[error("malformed merge entry (expected \"left right\"): {0:?}")]
    MalformedMerge(String),
    #[error("tokenizer build failed: {0}")]
    Build(String),
}

type HfTokenizer = TokenizerImpl<
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

pub struct BpeTokenizer {
    inner: HfTokenizer,
    vocab_size: usize,
    /// `Some(id)` when `tokenizer.ggml.add_bos_token` is true and
    /// `tokenizer.ggml.bos_token_id` is present — `encode()` prepends this
    /// id to every result. Missing this was a real, found-the-hard-way bug
    /// (not a hypothetical one): real llama.cpp prepends BOS by default
    /// whenever the GGUF says to, and every downstream position/attention
    /// computation depends on it — omitting it silently shifts every
    /// token's effective position by one, compounding with everything
    /// else in a forward pass. Found by comparing this crate's `encode()`
    /// output (5 tokens for "The capital of France is") against a real
    /// llama.cpp `eval-callback` run on the same prompt/file (6 tokens,
    /// `[2, 669, 6345, 302, 8987, 341]` — id `2` is BOS).
    bos_token_id: Option<u32>,
}

fn metadata_string_array(file: &GgufFile, key: &str) -> Result<Vec<String>, BpeTokenizerError> {
    match file.metadata.get(key) {
        Some(GgufValue::Array(items)) => Ok(items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()),
        _ => Err(BpeTokenizerError::MissingMetadata(key.to_string())),
    }
}

/// GGUF's real per-token type code (llama.cpp `LLAMA_TOKEN_TYPE_*`) — only
/// `CONTROL` matters here, everything else falls through as a normal vocab
/// entry. Absent on producers that don't emit it; callers must treat
/// "key missing" as "no control tokens to register", not an error, since
/// plenty of real GPT-2-style GGUF files never had a use for control tokens
/// at all.
const GGML_TOKEN_TYPE_CONTROL: u64 = 3;

/// `None` if the key is absent (nothing to register — not every GGUF has
/// this array); `Some(vec)` aligned 1:1 with `tokenizer.ggml.tokens` by
/// index otherwise.
fn metadata_token_types(file: &GgufFile) -> Option<Vec<u64>> {
    match file.metadata.get("tokenizer.ggml.token_type") {
        Some(GgufValue::Array(items)) => Some(items.iter().filter_map(GgufValue::as_u64).collect()),
        _ => None,
    }
}

/// llama.cpp's real `LLAMA_VOCAB_PRE_TYPE_TINY_AYA` thousands-style
/// digit-grouping split, `\d{1,3}(?=(?:\d{3})*\b)` — see this module's doc
/// comment for why the second (buggy) regex in that upstream case isn't
/// ported.
const TINY_AYA_DIGIT_GROUP_PATTERN: &str = r"\d{1,3}(?=(?:\d{3})*\b)";

/// Builds the pre-tokenizer for `pre` (the real `tokenizer.ggml.pre` value,
/// if present). Only `"tiny_aya"`/`"cohere2moe"` get family-specific
/// handling — every other value, including `None`, falls back to the
/// standard GPT-2 byte-level pre-tokenizer (this crate's baseline
/// behavior before this function existed).
fn pre_tokenizer_for(pre: Option<&str>) -> Result<PreTokenizerWrapper, BpeTokenizerError> {
    let byte_level = || PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, true));

    match pre {
        Some("tiny_aya" | "cohere2moe") => {
            let digit_split = Split::new(
                SplitPattern::Regex(TINY_AYA_DIGIT_GROUP_PATTERN.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|e| BpeTokenizerError::Build(e.to_string()))?;
            Ok(PreTokenizerWrapper::Sequence(Sequence::new(vec![
                PreTokenizerWrapper::Split(digit_split),
                byte_level(),
            ])))
        }
        _ => Ok(byte_level()),
    }
}

impl BpeTokenizer {
    /// # Errors
    ///
    /// Returns `UnsupportedModel` if `tokenizer.ggml.model` isn't `"gpt2"`,
    /// `MissingMetadata` if the vocab/merges arrays aren't present,
    /// `MalformedMerge` if a merge entry isn't a `"left right"` pair, or
    /// `Build` if the underlying `tokenizers` crate rejects the vocab.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, BpeTokenizerError> {
        let model = file.metadata_str("tokenizer.ggml.model").ok_or_else(|| {
            BpeTokenizerError::MissingMetadata("tokenizer.ggml.model".to_string())
        })?;
        if model != "gpt2" {
            return Err(BpeTokenizerError::UnsupportedModel(model.to_string()));
        }

        let tokens = metadata_string_array(file, "tokenizer.ggml.tokens")?;
        let raw_merges = metadata_string_array(file, "tokenizer.ggml.merges")?;

        let vocab: AHashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(id, tok)| (tok.clone(), u32::try_from(id).unwrap_or(u32::MAX)))
            .collect();

        let merges = raw_merges
            .iter()
            .map(|entry| {
                entry
                    .split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .ok_or_else(|| BpeTokenizerError::MalformedMerge(entry.clone()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let unk_token = file
            .metadata_u64("tokenizer.ggml.unknown_token_id")
            .and_then(|id| tokens.get(usize::try_from(id).ok()?).cloned());

        let mut builder = BPE::builder().vocab_and_merges(vocab, merges);
        if let Some(unk) = unk_token {
            builder = builder.unk_token(unk);
        }
        let bpe = builder
            .build()
            .map_err(|e| BpeTokenizerError::Build(e.to_string()))?;

        let mut inner: HfTokenizer = TokenizerImpl::new(ModelWrapper::BPE(bpe));
        inner.with_pre_tokenizer(Some(pre_tokenizer_for(
            file.metadata_str("tokenizer.ggml.pre"),
        )?));
        inner.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::new(
            false, true, true,
        ))));

        // Real, found-the-hard-way bug this fixes: control tokens like
        // `<|START_OF_TURN_TOKEN|>` are real single vocab entries (real ID
        // confirmed against North-Mini's own file, e.g. 255000), but the
        // byte-level BPE merge process shreds their literal text into 7-10
        // byte fragments instead of recognizing them atomically — no chat
        // template can be applied correctly until this is fixed, since even
        // hand-building the right prompt string would get re-fragmented on
        // `encode()`. `add_special_tokens` reuses each string's EXISTING
        // vocab id (confirmed by reading its implementation: it checks
        // `model.token_to_id` before minting a new one) — this only changes
        // segmentation, never remaps token ids other code already depends
        // on (e.g. the embedding table).
        if let Some(token_types) = metadata_token_types(file) {
            let control_tokens: Vec<AddedToken> = tokens
                .iter()
                .zip(token_types)
                .filter(|(_, token_type)| *token_type == GGML_TOKEN_TYPE_CONTROL)
                .map(|(content, _)| AddedToken::from(content.clone(), true))
                .collect();
            if !control_tokens.is_empty() {
                inner
                    .add_special_tokens(control_tokens)
                    .map_err(|e| BpeTokenizerError::Build(e.to_string()))?;
            }
        }

        let bos_token_id = if file
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .is_some_and(|v| matches!(v, GgufValue::Bool(true)))
        {
            file.metadata_u64("tokenizer.ggml.bos_token_id")
                .and_then(|id| u32::try_from(id).ok())
        } else {
            None
        };

        Ok(Self {
            inner,
            vocab_size: tokens.len(),
            bos_token_id,
        })
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self
            .inner
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default();
        if let Some(bos) = self.bos_token_id {
            ids.insert(0, bos);
        }
        ids
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, true).unwrap_or_default()
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer as _};

    /// No real GGUF file needed — directly exercises the `Split` stage's
    /// digit-grouping regex in isolation (not the full `Sequence` with
    /// `ByteLevel` after it — see the next test for why that distinction
    /// matters). `"1234567"` (7 digits) should split as `1 | 234 | 567` —
    /// the first group takes the `7 % 3 == 1` remainder, every group after
    /// it is exactly 3. `\b` in the pattern is a WORD boundary — it fires
    /// at end-of-string (or before whitespace/punctuation) but NOT between
    /// a digit and a following letter (both are word characters), so this
    /// deliberately ends the digit run at end-of-string, not mid-word.
    #[test]
    fn tiny_aya_digit_split_groups_by_thousands() {
        let split = Split::new(
            SplitPattern::Regex(TINY_AYA_DIGIT_GROUP_PATTERN.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .expect("build digit-group Split");
        let mut s = PreTokenizedString::from("a1234567");
        split.pre_tokenize(&mut s).expect("pre_tokenize");
        let pieces: Vec<&str> = s
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(piece, _, _)| piece)
            .collect();
        assert_eq!(pieces, vec!["a", "1", "234", "567"]);
    }

    /// The full `tiny_aya` `Sequence` (digit-`Split` then `ByteLevel`) on
    /// digits immediately followed by a letter, no space between them
    /// (`"1234567b"`): the digit-`Split` stage's `\b` never fires there (a
    /// digit-to-letter transition isn't a word boundary — both are word
    /// characters), so it leaves the whole run untouched; `ByteLevel`'s own
    /// regex still separates the letter run from the digit run (its own,
    /// unrelated character-class split), but does NOT further group the
    /// digits into 1/234/567. This is the real, expected combined
    /// behavior — worth a test specifically because it's easy to
    /// mis-attribute this split to the digit-grouping stage if you only
    /// look at the final pieces without checking which stage produced
    /// them (an earlier version of this test did exactly that).
    #[test]
    fn tiny_aya_full_sequence_does_not_group_digits_before_a_letter() {
        let pre = pre_tokenizer_for(Some("tiny_aya")).expect("build tiny_aya pre-tokenizer");
        let mut s = PreTokenizedString::from("a1234567b");
        pre.pre_tokenize(&mut s).expect("pre_tokenize");
        let pieces: Vec<&str> = s
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(piece, _, _)| piece)
            .collect();
        assert_eq!(pieces, vec!["a", "1234567", "b"]);
    }

    #[test]
    fn non_tiny_aya_pre_falls_back_to_byte_level() {
        for pre in [None, Some("olmo"), Some("llama3"), Some("default")] {
            let result = pre_tokenizer_for(pre);
            assert!(
                matches!(result, Ok(PreTokenizerWrapper::ByteLevel(_))),
                "pre={pre:?} should fall back to plain ByteLevel"
            );
        }
    }

    /// Requires `models/OLMoE-1B-7B-0125-Q2_K.gguf` at the workspace root
    /// (gitignored, ~2.56 GB — download with `hf download
    /// allenai/OLMoE-1B-7B-0125-GGUF OLMoE-1B-7B-0125-Q2_K.gguf --local-dir
    /// models`). Marked `#[ignore]` so plain `cargo test` doesn't require
    /// it.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn roundtrips_a_real_sentence_through_olmoe_vocab() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let f = File::open(&path).expect("download the OLMoE GGUF file first — see doc comment");
        let gguf = GgufFile::parse(BufReader::new(f)).expect("parse real gguf");

        let tok = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
        assert_eq!(tok.vocab_size(), 50304); // olmoe.embedding_length's vocab dim, confirmed via inspect

        let text = "The quick brown fox jumps over the lazy dog.";
        let ids = tok.encode(text);
        println!("{text:?} -> {ids:?}");
        assert!(
            !ids.is_empty(),
            "encoding should produce at least one token"
        );
        assert!(
            ids.iter().all(|&id| (id as usize) < tok.vocab_size()),
            "every token id must be within the real vocab"
        );

        let decoded = tok.decode(&ids);
        println!("decoded -> {decoded:?}");
        // Byte-level BPE round-trips are typically exact for plain ASCII
        // text with no special tokens involved.
        assert_eq!(decoded, text);
    }

    fn real_tokenizer() -> BpeTokenizer {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let f = File::open(&path).expect("download the OLMoE GGUF file first — see doc comment");
        let gguf = GgufFile::parse(BufReader::new(f)).expect("parse real gguf");
        BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges")
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn empty_string_encodes_and_decodes_without_panicking() {
        let tok = real_tokenizer();
        let ids = tok.encode("");
        assert!(
            ids.is_empty(),
            "empty input should produce no tokens, got {ids:?}"
        );
        assert_eq!(tok.decode(&[]), "");
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn whitespace_only_text_does_not_panic() {
        let tok = real_tokenizer();
        for text in ["   ", "\n\n\n", "\t \t", " "] {
            let ids = tok.encode(text);
            let decoded = tok.decode(&ids);
            println!("{text:?} -> {ids:?} -> {decoded:?}");
            assert!(ids.iter().all(|&id| (id as usize) < tok.vocab_size()));
        }
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn unicode_text_roundtrips() {
        let tok = real_tokenizer();
        // Emoji, accented Latin, and CJK — three different UTF-8 byte-width
        // classes byte-level BPE has to handle without corrupting anything.
        for text in ["café", "日本語", "hello 👋 world 🌍", "Ñoño"] {
            let ids = tok.encode(text);
            assert!(
                !ids.is_empty(),
                "{text:?} should produce at least one token"
            );
            assert!(ids.iter().all(|&id| (id as usize) < tok.vocab_size()));
            let decoded = tok.decode(&ids);
            println!("{text:?} -> {ids:?} -> {decoded:?}");
            assert_eq!(decoded, text, "unicode round-trip should be exact");
        }
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn repeated_punctuation_does_not_panic() {
        let tok = real_tokenizer();
        for text in ["!!!???", "...", "----------", "()()()"] {
            let ids = tok.encode(text);
            assert!(ids.iter().all(|&id| (id as usize) < tok.vocab_size()));
        }
    }

    /// Proves this crate really is model-agnostic, not just in theory: the
    /// exact same `BpeTokenizer::from_gguf` used for `OLMoE` above, run
    /// against a completely different architecture's real file
    /// (`cohere2moe`/North-Mini — see `inkwell-model-northmini`). North-Mini
    /// declares `tokenizer.ggml.pre = "tiny_aya"` (a family-specific
    /// pre-tokenizer regex this crate doesn't implement, see the module
    /// doc's "Known gap") but still declares `tokenizer.ggml.model =
    /// "gpt2"`, so encode/decode should still work — just not necessarily
    /// splitting identically to llama.cpp's own `tiny_aya` pre-tokenizer on
    /// every edge case.
    #[test]
    #[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
    fn roundtrips_a_real_sentence_through_northmini_vocab() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
        let f = File::open(&path).expect(
            "download the North-Mini GGUF file first — see inkwell-model-northmini's doc comment",
        );
        let gguf = GgufFile::parse(BufReader::new(f)).expect("parse real gguf");

        let tok = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
        assert_eq!(tok.vocab_size(), 262_144); // cohere2moe.embedding_length's vocab dim, confirmed via inspect

        let text = "The quick brown fox jumps over the lazy dog.";
        let ids = tok.encode(text);
        println!("{text:?} -> {ids:?}");
        assert!(
            !ids.is_empty(),
            "encoding should produce at least one token"
        );
        assert!(
            ids.iter().all(|&id| (id as usize) < tok.vocab_size()),
            "every token id must be within the real vocab"
        );

        // North-Mini's real header sets `tokenizer.ggml.add_bos_token =
        // true`, `bos_token_id = 2` — `encode()` prepends it (see
        // `BpeTokenizer::bos_token_id`'s doc comment for why this matters:
        // a real llama.cpp `eval-callback` run on this exact prompt/file
        // showed 6 input tokens, `[2, 669, ...]`, not 5). Confirmed here
        // rather than assumed: id 2 first, and the REST round-trips to the
        // original text exactly (BOS itself decodes to a literal
        // `<BOS_TOKEN>` marker, not empty, so it can't be included in a
        // plain string-equality round-trip check).
        assert_eq!(ids[0], 2, "expected BOS token id 2 prepended");
        let decoded = tok.decode(&ids[1..]);
        println!("decoded (minus BOS) -> {decoded:?}");
        assert_eq!(decoded, text);
    }

    /// The real Inkling-Small UD-IQ1_S split (shard 1 carries all 60
    /// metadata KVs and zero tensors, so 13 MB is enough to build the whole
    /// tokenizer — no need to touch the 75 GB of weights).
    ///
    /// Inkling declares `tokenizer.ggml.model = "gpt2"` and
    /// `tokenizer.ggml.pre = "inkling"`. That `pre` value is not in this
    /// crate's family table — nor in the vendored llama.cpp checkout — so it
    /// falls back to the plain GPT-2 byte-level pre-tokenizer (this module's
    /// "Known gap"). Plain prose is unaffected, which is what this test
    /// pins; numbers and unusual whitespace may still split differently from
    /// whatever `"inkling"` selects upstream.
    ///
    /// Also pinned: no id may land in the 966-token pad region above
    /// `inkling.unpadded_vocab_size` (200 058) when encoding ordinary text.
    /// Those ids exist only to pad `output.weight` to 201 024 rows; the
    /// model was never trained to emit them.
    #[test]
    #[ignore = "requires the real Inkling-Small UD-IQ1_S split under models/"]
    fn roundtrips_ascii_through_the_real_inkling_vocab() {
        /// `inkling.unpadded_vocab_size` from the real header.
        const UNPADDED: u32 = 200_058;

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/UD-IQ1_S/Inkling-Small-UD-IQ1_S-00001-of-00003.gguf");
        if !path.exists() {
            eprintln!("skipping: {path:?} not present");
            return;
        }
        let f = File::open(&path).expect("open shard 1");
        let gguf = GgufFile::parse(BufReader::new(f)).expect("parse shard 1 metadata");

        assert_eq!(gguf.metadata_str("tokenizer.ggml.pre"), Some("inkling"));
        let tok = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
        assert_eq!(tok.vocab_size(), 201_024);

        // `add_bos_token` is false in this file, so `encode` prepends
        // nothing and the round-trip is exact — unlike North-Mini above.
        for text in [
            "The capital of France is",
            "The quick brown fox jumps over the lazy dog.",
            "hello world",
            "a",
        ] {
            let ids = tok.encode(text);
            assert!(!ids.is_empty(), "{text:?} should produce tokens");
            assert!(
                ids.iter().all(|&id| id < UNPADDED),
                "{text:?} -> {ids:?} contains a padded-vocab id (>= {UNPADDED})"
            );
            assert_eq!(tok.decode(&ids), text, "round-trip must be exact");
        }

        // The exact prompt J4 generates from, recorded so a tokenizer change
        // that silently re-segments it is visible.
        assert_eq!(
            tok.encode("The capital of France is"),
            vec![976, 9029, 328, 10128, 382]
        );
    }

    /// Real bug this fixes, confirmed against the real file before writing
    /// the fix: `tokenizer.ggml.token_type` marks these 7 strings as
    /// `CONTROL` (type code 3) at real vocab ids 255000-255011, but without
    /// `add_special_tokens` the byte-level BPE merge process split each one
    /// into 7-10 fragments instead of recognizing it as the single reserved
    /// token it actually is — blocking any correct use of North-Mini's real
    /// Cohere2 chat template (`tokenizer.chat_template` in the same file).
    #[test]
    #[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
    fn control_tokens_encode_atomically_on_northmini_vocab() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
        let f = File::open(&path).expect(
            "download the North-Mini GGUF file first — see inkwell-model-northmini's doc comment",
        );
        let gguf = GgufFile::parse(BufReader::new(f)).expect("parse real gguf");
        let tok = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");

        // (control string, real vocab id — confirmed by direct probe
        // against this exact file before implementing the fix)
        let control_tokens = [
            ("<|START_OF_TURN_TOKEN|>", 255_000u32),
            ("<|END_OF_TURN_TOKEN|>", 255_001),
            ("<|USER_TOKEN|>", 255_002),
            ("<|CHATBOT_TOKEN|>", 255_003),
            ("<|SYSTEM_TOKEN|>", 255_004),
            ("<|START_THINKING|>", 255_010),
            ("<|END_THINKING|>", 255_011),
        ];
        for (text, expected_id) in control_tokens {
            let ids = tok.encode(text);
            // `encode()` also prepends BOS (id 2) — real content is ids[1..].
            let content_ids = &ids[1..];
            assert_eq!(
                content_ids,
                [expected_id],
                "{text:?} should encode to exactly its own reserved id, not be split by BPE merges"
            );
        }

        // A real turn built from these atomic pieces must encode to exactly
        // BOS + the 3 control ids + the plain-text ids for "hello" in
        // between — proves the fix works end-to-end on a realistic
        // multi-token string, not just on isolated single-token probes.
        // `decode()` skips special tokens by design (`self.inner.decode(ids,
        // true)` — HuggingFace's own "special tokens are removed when
        // decoding" convention, exactly what `add_special_tokens`'s own doc
        // comment promises), so only the plain-text content round-trips.
        let turn = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>hello<|END_OF_TURN_TOKEN|>";
        let ids = tok.encode(turn);
        assert_eq!(
            ids[1], 255_000,
            "START_OF_TURN_TOKEN must stay atomic inside a real turn string"
        );
        assert_eq!(
            ids[2], 255_002,
            "USER_TOKEN must stay atomic inside a real turn string"
        );
        assert_eq!(
            *ids.last().unwrap(),
            255_001,
            "END_OF_TURN_TOKEN must stay atomic inside a real turn string"
        );
        let decoded = tok.decode(&ids[1..]);
        assert_eq!(
            decoded, "hello",
            "decode skips special tokens by design; plain text must still round-trip"
        );
    }
}
