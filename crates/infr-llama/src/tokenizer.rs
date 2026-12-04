//! GGUF-embedded tokenizer construction (byte-level BPE + SentencePiece).
//! Mechanically split out of `lib.rs` (no logic change).
use crate::{
    BAILINGMOE_PRE_RE, DEEPSEEK_CODER_PRE_RES, DEEPSEEK_LLM_PRE_RES, DEEPSEEK_V3_PRE_RES,
    LLAMA4_PRE_RE, QWEN2_PRE_RE, QWEN35_PRE_RE,
};
use anyhow::{anyhow, bail, Context, Result};
use infr_core::loader::{MetaValue, Metadata};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence as PreSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{AddedToken, DecoderWrapper, SplitDelimiterBehavior, Tokenizer};

// Successive splits from the pinned V4.1 tokenizer.json (revision 08c8657f...).
// The GGUF names this pre-tokenizer joyai-llm; falling through to GPT-2 changes token IDs.
const JOYAI_PRE_RES: &[&str] = &[
    r##"\p{N}{1,3}"##,
    r##"[一-龥぀-ゟ゠-ヿ]+"##,
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^
\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[
]*|\s*[
]+|\s+(?!\S)|\s+"##,
];

/// The `tokenizer.ggml.merges` line grammar: each entry is `"left right"`, ONE space, and the
/// right half may itself contain spaces (SPM pieces are `▁`-prefixed, but a byte-level BPE piece
/// can be a literal space) — hence `splitn(2, ' ')`, not `split`. Entries that are not strings, or
/// that have no space at all, are dropped rather than erroring: a merge we cannot read is one the
/// BPE simply never applies, which degrades tokenization instead of refusing to load the model.
///
/// Single-sources the grammar for both tokenizer families. `build_tokenizer` (gpt2 BPE) and
/// `build_spm_tokenizer` (gemma4's explicit merges) each spelled this expression out; a fix to one
/// copy — the `splitn` bound in particular — silently did not reach the other, and the two families
/// would then disagree about what a merge line means while both claiming to read the same key.
fn parse_merges(arr: &[MetaValue]) -> Vec<(String, String)> {
    arr.iter()
        .filter_map(|m| {
            let s = m.as_str()?;
            let mut it = s.splitn(2, ' ');
            Some((it.next()?.to_string(), it.next()?.to_string()))
        })
        .collect()
}

/// Register `tokenizer.ggml.token_type` 3 (CONTROL) and 4 (USER_DEFINED) tokens on `tok`, matching
/// HF: control tokens are SPECIAL (`AddedToken::from(s, true)`), user-defined ones are normal added
/// tokens. Both encode atomically; only the special ones are dropped by
/// `decode(.., skip_special=true)`. Generated chat text instead uses [`crate::decode_output`],
/// which also preserves protocol delimiters marked CONTROL by newer tokenizers such as Qwen4.
///
/// Absent `token_type` ⇒ nothing to register. The empty-vec guards are kept because `add_tokens` /
/// `add_special_tokens` on an empty slice still bump the tokenizer's added-vocab bookkeeping, and
/// the ORDER (added before specials) is load-bearing: a string appearing in both lists must end up
/// special, and the later call wins.
///
/// This is the single copy of a policy that used to be written out verbatim in both
/// [`build_tokenizer`] and [`build_spm_tokenizer`]. The two copies were already drifting in their
/// comments about which type meant what, and any new token_type the GGUF spec grows would have had
/// to be added twice — with the SPM family (which loads llama/gemma) the easy one to miss.
fn register_token_types(md: &Metadata, toks: &[MetaValue], tok: &mut Tokenizer) {
    let Some(types) = md
        .get("tokenizer.ggml.token_type")
        .and_then(MetaValue::as_arr)
    else {
        return;
    };
    let mut specials = Vec::new();
    let mut added = Vec::new();
    for (i, ty) in types.iter().enumerate() {
        let Some(s) = toks.get(i).and_then(MetaValue::as_str) else {
            continue;
        };
        match ty.as_u64() {
            Some(3) => specials.push(AddedToken::from(s.to_string(), true)),
            Some(4) => added.push(AddedToken::from(s.to_string(), false)),
            _ => {}
        }
    }
    if !added.is_empty() {
        tok.add_tokens(&added);
    }
    if !specials.is_empty() {
        tok.add_special_tokens(&specials);
    }
}

/// Build an HF `Tokenizer` from the GGUF's embedded vocab (`tokenizer.ggml.*`). Supports the
/// GPT-2 byte-level BPE family (Qwen/Llama-3/SmolLM etc., `tokenizer.ggml.model == "gpt2"`):
/// vocab from `.tokens`, merges from `.merges`, ByteLevel pre-tokenizer + decoder, and control /
/// user-defined tokens (token_type 3/4, e.g. `<|im_start|>`) registered as special so they encode
/// atomically. SentencePiece (`model == "llama"`) isn't built here — pass a `tokenizer.json`.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn build_tokenizer(g: &Gguf) -> Result<Tokenizer> {
    let md = g.metadata();
    let model = md.str("tokenizer.ggml.model").unwrap_or("");
    match model {
        "gpt2" => {}
        // SentencePiece (llama/gemma3/gemma4): a byte-fallback BPE with a Metaspace (▁) word-boundary
        // scheme. gemma4 ships explicit merges; llama/gemma3 reconstruct them from the token scores.
        "llama" | "gemma4" => return build_spm_tokenizer(g),
        other => bail!(
            "can't derive a tokenizer from tokenizer.ggml.model={other:?} \
             (only gpt2 BPE / llama SPM); pass a tokenizer.json sidecar instead"
        ),
    }
    build_bpe_tokenizer_from_metadata(md)
}

fn build_bpe_tokenizer_from_metadata(md: &Metadata) -> Result<Tokenizer> {
    let toks = md
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_arr)
        .context("gguf missing tokenizer.ggml.tokens")?;
    let vocab: std::collections::HashMap<String, u32> = toks
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.as_str().map(|s| (s.to_string(), i as u32)))
        .collect();
    let merges = parse_merges(
        md.get("tokenizer.ggml.merges")
            .and_then(MetaValue::as_arr)
            .context("gguf missing tokenizer.ggml.merges")?,
    );
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        // Qwen4's tiktoken-compatible encoding first accepts a complete pre-token when it is
        // already in the vocabulary. Qwen3.5 uses the same regex but keeps ordinary BPE merges.
        .ignore_merges(md.str("tokenizer.ggml.pre") == Some("qwen4"))
        .build()
        .map_err(|e| anyhow!("build bpe: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    let add_prefix = matches!(
        md.get("tokenizer.ggml.add_space_prefix"),
        Some(MetaValue::Bool(true))
    );
    let pre = md.str("tokenizer.ggml.pre").unwrap_or("default");
    // qwen2/llama4 both split on a SINGLE regex before ByteLevel (matching HF); only the pattern
    // differs. DeepSeek pre-types apply a LIST of successive Split pre-tokenizers (see §0.2 of
    // docs/deepseek.md, and [`build_multi_split_seq`] for the token-id evidence that N successive
    // Isolated splits reproduce llama.cpp's sequential application).
    // The sequences below follow llama.cpp's `src/llama-vocab.cpp` verbatim.
    //
    // llama.cpp additionally sets `clean_spaces = false` for all three DeepSeek pre-types. Nothing
    // is needed here to match that: `clean_spaces` is read in exactly one place, the DETOKENIZER
    // (`llama_vocab::impl::detokenize`), where it drops the space before `?!.,`, strips a lone
    // apostrophe between spaces, and closes up `'s`/`'m`/`'re`/`'ve`. It never runs during
    // encoding. llama.cpp turns it ON for every BPE vocab and the DeepSeek arms turn it back off;
    // infr detokenizes through `tokenizers::Tokenizer::decode`, which has no such pass at all, so
    // infr is unconditionally in the `clean_spaces = false` state the DeepSeek arms ask for.
    match pre {
        "joyai-llm" => {
            tok.with_pre_tokenizer(Some(build_multi_split_seq(JOYAI_PRE_RES)?));
        }
        "deepseek-llm" => {
            let seq = build_multi_split_seq(DEEPSEEK_LLM_PRE_RES.as_slice())?;
            tok.with_pre_tokenizer(Some(seq));
        }
        "deepseek-coder" => {
            let seq = build_multi_split_seq(DEEPSEEK_CODER_PRE_RES.as_slice())?;
            tok.with_pre_tokenizer(Some(seq));
        }
        "deepseek-v3" => {
            let seq = build_multi_split_seq(DEEPSEEK_V3_PRE_RES.as_slice())?;
            tok.with_pre_tokenizer(Some(seq));
        }
        "qwen2" | "qwen35" | "qwen4" | "llama4" | "bailingmoe2" => {
            let re = if pre == "qwen2" {
                QWEN2_PRE_RE
            } else if matches!(pre, "qwen35" | "qwen4") {
                QWEN35_PRE_RE
            } else if pre == "bailingmoe2" {
                BAILINGMOE_PRE_RE
            } else {
                LLAMA4_PRE_RE
            };
            // Sequence[ Split(pre regex, Isolated), ByteLevel(use_regex=false) ] — matches HF.
            let split = Split::new(
                SplitPattern::Regex(re.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|e| anyhow!("split pretokenizer: {e}"))?;
            let seq = PreSequence::new(vec![
                PreTokenizerWrapper::Split(split),
                PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
            ]);
            tok.with_pre_tokenizer(Some(seq));
        }
        _ => {
            tok.with_pre_tokenizer(Some(ByteLevel::new(add_prefix, true, true)));
        }
    }
    tok.with_decoder(Some(ByteLevelDecoder::default()));
    // Control (type 3, e.g. <|im_end|>) as SPECIAL, user-defined (type 4, e.g. <think>) as normal
    // added tokens — see [`register_token_types`].
    register_token_types(md, toks, &mut tok);
    Ok(tok)
}

/// The global ordering of reconstructed SPM merge candidates, keyed by `(score, id_l, id_r)`:
/// score DESCENDING (a higher GGUF score is an EARLIER merge), ties broken by `(id_l, id_r)`
/// ASCENDING. That exact ordering is load-bearing — it is what reproduces HF `SpmConverter`'s
/// merge ranking, and flipping either half silently re-tokenizes every prompt on a llama/gemma3
/// GGUF (no merges array, so the ranks come from here). Factored out of
/// [`build_spm_tokenizer`] only so a test can pin it without a model file.
///
/// Scores compare with [`f64::total_cmp`], NOT `partial_cmp().unwrap_or(Equal)`. A NaN score — a
/// corrupt or hand-edited `tokenizer.ggml.scores` — makes the `unwrap_or(Equal)` comparator
/// non-transitive (NaN is "equal" to everything, but the things it ties with are not equal to each
/// other), and Rust's sort DETECTS that and panics with "user-provided comparison function does not
/// correctly implement a total order". So a bad score used to abort model load inside the sort with
/// an error about our comparator instead of about the file. `total_cmp` is a genuine total order
/// over every f64 including NaN, so the sort completes and the corrupt entry merely ranks
/// consistently (NaN sorts to one end) rather than taking the process down.
fn spm_merge_order(a: (f64, u32, u32), b: (f64, u32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2)))
}

/// Build a `PreSequence` for a list of successive `Split` pre-tokenizers (DeepSeek's multi-regex
/// approach — see docs/deepseek.md §0.2). Each regex splits the output of the previous one in
/// order, followed by `ByteLevel`; mirrors llama.cpp's `unicode_regex_split` pipeline.
///
/// That N successive `Isolated` splits reproduce llama.cpp's sequential `unicode_regex_split` is
/// no longer an assumption: it was checked against `llama-tokenize` token ids on the V2-Lite-Chat
/// Q4_K_M GGUF (`tokenizer.ggml.pre == "deepseek-llm"`, so the six-regex list), agreeing exactly on
/// every text of a battery covering digits, CJK, Hangul, Greek, Hebrew, Arabic, Devanagari,
/// punctuation runs, mixed scripts, emoji, CRLF and non-ASCII whitespace. The comparison has teeth:
/// re-breaking `DEEPSEEK_LLM_PRE_RES[2]` made it disagree with llama.cpp. `deepseek-coder` and
/// `deepseek-v3` are structurally identical but were NOT checked against ids — no GGUF with either
/// pre-type was available. [`build_tokenizer`]'s tests pin all three at the boundary level.
fn build_multi_split_seq(patterns: &[&str]) -> Result<PreSequence> {
    let mut parts: Vec<PreTokenizerWrapper> = patterns
        .iter()
        .map(|re| {
            Split::new(
                SplitPattern::Regex(re.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(|e| anyhow!("split pretokenizer: {e}"))
        })
        .collect::<Result<_, _>>()?;
    parts.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, false, false,
    )));
    Ok(PreSequence::new(parts))
}

/// Build a byte-fallback BPE from an SPM-family GGUF. Gemma4 supplies merges and splits only
/// newline runs; legacy llama/gemma tokenizers reconstruct merges and retain word splitting.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn build_spm_tokenizer(g: &Gguf) -> Result<Tokenizer> {
    build_spm_tokenizer_from_metadata(g.metadata())
}

fn build_spm_tokenizer_from_metadata(md: &Metadata) -> Result<Tokenizer> {
    let toks = md
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_arr)
        .context("gguf missing tokenizer.ggml.tokens")?;
    let token_strs: Vec<String> = toks
        .iter()
        .map(|t| t.as_str().unwrap_or("").to_string())
        .collect();
    let vocab: std::collections::HashMap<String, u32> = token_strs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    // Merge list for the greedy BPE. gemma4 ships explicit `merges` ("left right", ▁ for spaces);
    // llama/gemma3 don't, so reconstruct them from the token scores the same way HF's SpmConverter
    // builds `LlamaTokenizerFast` (the GGUF scores are negative merge RANKS, not unigram log-probs —
    // a Unigram model would maximize their sum and wrongly split common words). For every piece, each
    // split into two existing pieces is a candidate merge, globally ordered by the merged piece's
    // score (descending = earliest), ties broken by piece ids; greedy BPE over these reproduces SPM.
    let merges: Vec<(String, String)> =
        if let Some(arr) = md.get("tokenizer.ggml.merges").and_then(MetaValue::as_arr) {
            parse_merges(arr)
        } else {
            let scores = md
                .get("tokenizer.ggml.scores")
                .and_then(MetaValue::as_arr)
                .context("gguf needs tokenizer.ggml.merges or .scores for the SPM tokenizer")?;
            // (score, id_l, id_r, l, r) per candidate — global sort by score desc, then (id_l, id_r).
            let mut cand: Vec<(f64, u32, u32, &str, &str)> = Vec::new();
            for (i, piece) in token_strs.iter().enumerate() {
                if piece.len() < 2 {
                    continue;
                }
                let score = scores.get(i).and_then(MetaValue::as_f64).unwrap_or(0.0);
                for (b, _) in piece.char_indices().skip(1) {
                    let (l, r) = piece.split_at(b);
                    if let (Some(&il), Some(&ir)) = (vocab.get(l), vocab.get(r)) {
                        cand.push((score, il, ir, l, r));
                    }
                }
            }
            cand.sort_by(|a, b| spm_merge_order((a.0, a.1, a.2), (b.0, b.1, b.2)));
            cand.into_iter()
                .map(|(_, _, _, l, r)| (l.to_string(), r.to_string()))
                .collect()
        };
    let unk = md
        .get("tokenizer.ggml.unknown_token_id")
        .and_then(MetaValue::as_u64)
        .and_then(|i| token_strs.get(i as usize).cloned())
        .unwrap_or_else(|| "<unk>".to_string());
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .unk_token(unk)
        .byte_fallback(true)
        .fuse_unk(true)
        .build()
        .map_err(|e| anyhow!("build spm bpe: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    // SPM: spaces -> U+2581; Gemma4 BPE must still see consecutive spaces and whole lines.
    let add_prefix = matches!(
        md.get("tokenizer.ggml.add_space_prefix"),
        Some(MetaValue::Bool(true))
    );
    let scheme = if add_prefix {
        PrependScheme::First
    } else {
        PrependScheme::Never
    };
    if md.str("tokenizer.ggml.model") == Some("gemma4") {
        let newlines = Split::new(
            SplitPattern::Regex(r"[^\n]+|[\n]+".into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow!("gemma4 newline pretokenizer: {e}"))?;
        tok.with_pre_tokenizer(Some(PreSequence::new(vec![
            PreTokenizerWrapper::Metaspace(Metaspace::new('▁', scheme, false)),
            PreTokenizerWrapper::Split(newlines),
        ])));
    } else {
        tok.with_pre_tokenizer(Some(Metaspace::new('▁', scheme, true)));
    }
    // Decode: reassemble byte-fallback bytes, fuse, then map ▁→space (Metaspace decoder).
    let dec = DecoderSequence::new(vec![
        DecoderWrapper::ByteFallback(ByteFallback::default()),
        DecoderWrapper::Fuse(Fuse::default()),
        DecoderWrapper::Metaspace(Metaspace::new('▁', scheme, true)),
    ]);
    tok.with_decoder(Some(dec));
    // CONTROL tokens (type 3, e.g. <bos>/<start_of_turn>/<end_of_turn>) encode atomically as
    // special; USER_DEFINED (type 4) as normal added tokens — see [`register_token_types`].
    register_token_types(md, toks, &mut tok);
    Ok(tok)
}

#[cfg(test)]
mod tokenizer_tests {
    use super::*;
    use crate::sampling::{sample_logits, Sampler};

    fn qwen_bpe_metadata(pre: &str) -> Metadata {
        let mut md = Metadata::default();
        md.kv
            .insert("tokenizer.ggml.pre".into(), MetaValue::Str(pre.into()));
        md.kv.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Arr(
                ["a", "b", "c", "ab", "abc", "1", "2", "12"]
                    .into_iter()
                    .map(|s| MetaValue::Str(s.into()))
                    .collect(),
            ),
        );
        md.kv.insert(
            "tokenizer.ggml.merges".into(),
            MetaValue::Arr(vec![MetaValue::Str("a b".into())]),
        );
        md
    }

    #[test]
    fn qwen4_uses_whole_vocab_pieces_and_single_digit_boundaries() {
        let tok = build_bpe_tokenizer_from_metadata(&qwen_bpe_metadata("qwen4")).unwrap();
        assert_eq!(tok.encode("abc", false).unwrap().get_ids(), [4]);
        // ignore_merges must not cross the regex's one-digit boundary, even when "12" exists.
        assert_eq!(tok.encode("12", false).unwrap().get_ids(), [5, 6]);
        assert_eq!(tok.decode(&[4, 5, 6], false).unwrap(), "abc12");
    }

    #[test]
    fn qwen35_keeps_merge_ranks_for_the_same_vocab() {
        let tok = build_bpe_tokenizer_from_metadata(&qwen_bpe_metadata("qwen35")).unwrap();
        assert_eq!(tok.encode("abc", false).unwrap().get_ids(), [3, 2]);
        assert_eq!(tok.encode("12", false).unwrap().get_ids(), [5, 6]);
    }

    #[test]
    fn qwen4_real_vocab_matches_official_compat_tokenizer() {
        let (Ok(gguf), Ok(reference)) = (
            std::env::var("MOE4ALL_TEST_QWEN4_GGUF"),
            std::env::var("MOE4ALL_TEST_QWEN4_TOKENIZER_JSON"),
        ) else {
            return;
        };
        let g = Gguf::open(std::path::Path::new(&gguf)).unwrap();
        let ours = build_tokenizer(&g).unwrap();
        let reference = Tokenizer::from_file(reference).unwrap();
        for text in [
            "Hello, world!",
            "1234567890 3.141592653589793 1e-12",
            "你好，请用中文介绍长江流域的水文特点。",
            "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n",
            "{\"name\": \"测试\", \"value\": 1.25, \"ok\": true}",
            "I'm sure we'll test every path. DON'T skip it!",
            "Cafe\u{301} Ελληνικά Привет مرحبا नमस्ते",
            "\t    \r\n\n a  b \u{a0}. b",
            "👩‍💻🙂中文English混合 日本語 한국어",
            "https://example.com/a?q=1&v=2#anchor",
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
            "<think>check</think><tool_call>{\"name\":\"test\"}</tool_call>",
        ] {
            let actual = ours.encode(text, false).unwrap();
            let expected = reference.encode(text, false).unwrap();
            assert_eq!(actual.get_ids(), expected.get_ids(), "{text:?}");
            assert_eq!(ours.decode(actual.get_ids(), false).unwrap(), text);
        }
    }

    #[test]
    fn qwen4_real_output_protocol_survives_both_tokenizer_sources() {
        let (Ok(gguf), Ok(sidecar)) = (
            std::env::var("MOE4ALL_TEST_QWEN4_GGUF"),
            std::env::var("MOE4ALL_TEST_QWEN4_TOKENIZER_JSON"),
        ) else {
            return;
        };
        let g = Gguf::open(std::path::Path::new(&gguf)).unwrap();
        for tokenizer in [
            build_tokenizer(&g).unwrap(),
            Tokenizer::from_file(sidecar).unwrap(),
        ] {
            let text = "<think>check</think><tool_call><function=test><parameter=value>42</parameter></function></tool_call>";
            let ids = tokenizer.encode(text, false).unwrap();
            // Reproduce the production bug without inference: ordinary skip-special decoding
            // loses both the reasoning close and the tool envelope in the published Qwen4 vocab.
            let legacy = tokenizer.decode(ids.get_ids(), true).unwrap();
            assert!(!legacy.contains("</think>"));
            assert!(!legacy.contains("<tool_call>"));
            let decoded = crate::decode_output(&tokenizer, ids.get_ids()).unwrap();
            assert_eq!(decoded, text);
            let (reasoning, content) = infr_chat::split_reasoning(&decoded);
            let (clean, calls) = infr_chat::parse_any_tool_calls(&content);
            assert_eq!(reasoning, "check");
            assert!(clean.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "test");
            assert_eq!(calls[0].arguments, serde_json::json!({"value": 42}));
            for marker in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
                let id = tokenizer.token_to_id(marker).unwrap();
                assert_eq!(tokenizer.encode(marker, false).unwrap().get_ids(), [id]);
            }
            for marker in [
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<|image_pad|>",
            ] {
                let id = tokenizer.token_to_id(marker).unwrap();
                assert_eq!(crate::decode_output(&tokenizer, &[id]).unwrap(), "");
            }
        }
    }

    fn spm_metadata(model: &str) -> Metadata {
        let mut md = Metadata::default();
        md.kv
            .insert("tokenizer.ggml.model".into(), MetaValue::Str(model.into()));
        md.kv.insert(
            "tokenizer.ggml.add_space_prefix".into(),
            MetaValue::Bool(false),
        );
        let tokens = [
            "<unk>",
            "\u{2581}",
            "\u{2581}\u{2581}",
            "\u{2581}\u{2581}\u{2581}\u{2581}",
            "a",
            "b",
            "\n",
            "\n\n",
            "a\n",
            "\u{2581}a",
            "\t",
            "\r",
            "\u{4e2d}",
        ];
        md.kv.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Arr(
                tokens
                    .iter()
                    .map(|s| MetaValue::Str(s.to_string()))
                    .collect(),
            ),
        );
        md.kv.insert(
            "tokenizer.ggml.merges".into(),
            MetaValue::Arr(
                [
                    "\u{2581} \u{2581}",
                    "\u{2581}\u{2581} \u{2581}\u{2581}",
                    "\n \n",
                    "a \n",
                    "\u{2581} a",
                ]
                .iter()
                .map(|s| MetaValue::Str(s.to_string()))
                .collect(),
            ),
        );
        md
    }

    #[test]
    fn gemma4_preserves_space_merges_but_isolates_newline_runs() {
        let tok = build_spm_tokenizer_from_metadata(&spm_metadata("gemma4")).unwrap();
        for (text, ids) in [
            ("", vec![]),
            ("    ", vec![3]),
            ("a  b", vec![4, 2, 5]),
            ("    a\n", vec![3, 4, 6]),
            ("a\n\nb", vec![4, 7, 5]),
            ("\t\u{4e2d}\r\n", vec![10, 12, 11, 6]),
        ] {
            let encoded = tok.encode(text, false).unwrap();
            assert_eq!(encoded.get_ids(), ids, "{text:?}");
            assert_eq!(tok.decode(encoded.get_ids(), false).unwrap(), text);
        }
    }

    #[test]
    fn legacy_spm_keeps_word_splitting() {
        let tok = build_spm_tokenizer_from_metadata(&spm_metadata("llama")).unwrap();
        assert_eq!(tok.encode("    ", false).unwrap().get_ids(), [1, 1, 1, 1]);
    }

    #[test]
    fn gemma4_preserves_registered_protocol_tokens() {
        let mut md = spm_metadata("gemma4");
        let Some(MetaValue::Arr(tokens)) = md.kv.get_mut("tokenizer.ggml.tokens") else {
            unreachable!()
        };
        tokens.extend([
            MetaValue::Str("<turn|>".into()),
            MetaValue::Str("<|channel>".into()),
        ]);
        let mut types = vec![MetaValue::U64(1); tokens.len()];
        types[13] = MetaValue::U64(3);
        types[14] = MetaValue::U64(4);
        md.kv
            .insert("tokenizer.ggml.token_type".into(), MetaValue::Arr(types));
        let tok = build_spm_tokenizer_from_metadata(&md).unwrap();
        let ids = tok.encode("<|channel>a<turn|>", false).unwrap();
        assert_eq!(ids.get_ids(), [14, 4, 13]);
        assert_eq!(tok.decode(ids.get_ids(), true).unwrap(), "<|channel>a");
    }

    // Optional real-vocab fixture: a metadata-only GGUF is sufficient; weights are never read.
    #[test]
    fn gemma4_real_vocab_token_ids() {
        let Ok(path) = std::env::var("MOE4ALL_TEST_GEMMA4_GGUF") else {
            eprintln!("skip: set MOE4ALL_TEST_GEMMA4_GGUF to the issue #126 Q6 metadata fixture");
            return;
        };
        let g = Gguf::open(std::path::Path::new(&path)).unwrap();
        let tok = build_tokenizer(&g).unwrap();
        assert_eq!(crate::resolve_chat_eos(g.metadata(), &tok, 1), [1, 106, 50]);
        for (text, ids) in [
            ("Hello", vec![9259]),
            (" of the", vec![529, 506]),
            (
                "    return 1;\n",
                vec![140, 2060, 236743, 236770, 236793, 107],
            ),
            ("\n\n", vec![108]),
            ("a  b", vec![236746, 138, 236763]),
            ("a\n\nb", vec![236746, 108, 236763]),
            ("    ", vec![140]),
            (
                "{\n    \"action\": \"chat\"\n}",
                vec![
                    236782, 107, 140, 236775, 2064, 1083, 623, 12952, 236775, 107, 236783,
                ],
            ),
        ] {
            let encoded = tok.encode(text, false).unwrap();
            assert_eq!(encoded.get_ids(), ids, "{text:?}");
            assert_eq!(tok.decode(encoded.get_ids(), false).unwrap(), text);
        }
    }

    /// The chunk boundaries a DeepSeek pre-tokenizer sequence yields, as slices of the ORIGINAL
    /// text. [`build_multi_split_seq`] ends the sequence with `ByteLevel`, which rewrites each
    /// chunk's CONTENT (a space becomes `\u{0120}`, every non-ASCII byte a printable stand-in),
    /// so this reads the original-referential offsets instead of the chunk strings. Those offsets
    /// are the boundaries the BPE then merges within, and they are exactly what a wrong character
    /// class moves — which is the thing under test.
    fn pre_chunks(patterns: &[&str], text: &str) -> Vec<String> {
        use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
        let seq = build_multi_split_seq(patterns).expect("pattern list must compile");
        let mut pre = PreTokenizedString::from(text);
        seq.pre_tokenize(&mut pre).expect("pre-tokenize");
        pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(_, (start, end), _)| text[start..end].to_string())
            .collect()
    }

    /// The three DeepSeek pre-tokenizer regex lists, pinned by the chunk boundaries they produce.
    ///
    /// These constants are transcribed from llama.cpp's `src/llama-vocab.cpp`, and a wrong
    /// character inside a class does not fail to compile, does not error and does not crash — it
    /// silently moves a chunk boundary, which silently changes token ids, which silently changes
    /// the model's output. Two such slips shipped (`docs/backlog.md` B43), and the `deepseek-llm`
    /// table below has rows that go red under each of them:
    ///
    /// * The Hebrew rows catch `DEEPSEEK_LLM_PRE_RES[2]` opening its quote range with `\u{0027}`
    ///   instead of `\u{2018}`. That runs the class from U+0027 to U+201F — most of the BMP,
    ///   including Hebrew, Arabic, Devanagari and the ASCII digits — so split #3 swallowed the
    ///   Hebrew word together with the full stop after it. Nothing after split #3 matches Hebrew,
    ///   so no later split puts that boundary back.
    /// * The `\u{2139}\u{213A}\u{213F}` row catches `DEEPSEEK_LLM_PRE_RES[1]` having
    ///   `\u{2139}-\u{213F}` where the reference has `\u{2139}\u{213C}-\u{213F}`.
    ///   The two extra letters made split #2 run all three characters together as one word.
    ///
    /// The `"a \u{00A0}. b"` row is the one that was shown to move real TOKEN IDS, not just
    /// boundaries: with the broken class, `\u{00A0}` (NO-BREAK SPACE, and NBSP before punctuation
    /// is ordinary French typography and ordinary scraped HTML) is pulled into split #3 together
    /// with the space before it and the full stop after it. On the V2-Lite vocab that turns
    /// llama.cpp's `[64, 207, 1202, 13, 270]` into `[64, 30683, 13, 270]`. The Hebrew and
    /// letterlike rows above move boundaries but happen NOT to move ids on that vocab, because it
    /// has no merge spanning the boundary they lose — so they guard the pre-tokenizer, while this
    /// row also guards the observable end of it.
    ///
    /// `deepseek-coder` and `deepseek-v3` were byte-identical to the reference when this was
    /// written (verified codepoint by codepoint against `llama-vocab.cpp`); their tables are here
    /// so the next slip lands on a red test rather than on a user. The differences between the
    /// three tables are real behaviour, not noise: `deepseek-coder` splits digits one at a time
    /// (`\p{N}`, no `+`) and matches Hebrew through `\p{L}`, while `deepseek-v3` keeps
    /// `(x` together because its final pattern binds an opening delimiter to the letters after it.
    #[test]
    fn deepseek_pre_split_boundaries_match_the_reference_lists() {
        fn check(name: &str, patterns: &[&str], cases: &[(&str, &[&str])]) {
            for (text, want) in cases {
                let got = pre_chunks(patterns, text);
                assert_eq!(
                    got, *want,
                    "{name} chunk boundaries moved for {text:?}\n  got  {got:?}\n  want {want:?}"
                );
            }
        }

        check(
            "deepseek-llm",
            DEEPSEEK_LLM_PRE_RES.as_slice(),
            &[
                ("a \u{00A0}. b", &["a", " ", "\u{00A0}.", " b"]),
                ("שלום.", &["שלום", "."]),
                ("עברית 42 test.", &["עברית ", "42", " test", "."]),
                ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
                ("3.14", &["3", ".", "14"]),
                (
                    "50% off, 2 items?",
                    &["50", "%", " off", ",", " ", "2", " items", "?"],
                ),
                ("中文 汉字。", &["中文", " ", "汉字", "。"]),
                (
                    "def f(x): return x*2\n",
                    &["def", " f", "(", "x", "):", " return", " x", "*", "2", "\n"],
                ),
            ],
        );
        check(
            "deepseek-coder",
            DEEPSEEK_CODER_PRE_RES.as_slice(),
            &[
                ("a \u{00A0}. b", &["a", " ", "\u{00A0}.", " b"]),
                ("שלום.", &["שלום", "."]),
                ("עברית 42 test.", &["עברית", " ", "4", "2", " test", "."]),
                ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
                ("3.14", &["3", ".", "1", "4"]),
                (
                    "50% off, 2 items?",
                    &["5", "0", "%", " off", ",", " ", "2", " items", "?"],
                ),
                ("中文 汉字。", &["中文", " ", "汉字", "。"]),
                (
                    "def f(x): return x*2\n",
                    &["def", " f", "(", "x", "):", " return", " x", "*", "2", "\n"],
                ),
            ],
        );
        check(
            "deepseek-v3",
            DEEPSEEK_V3_PRE_RES.as_slice(),
            &[
                ("a \u{00A0}. b", &["a", " ", "\u{00A0}", ".", " b"]),
                ("שלום.", &["שלום", "."]),
                ("עברית 42 test.", &["עברית", " ", "42", " test", "."]),
                ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
                ("3.14", &["3", ".", "14"]),
                (
                    "50% off, 2 items?",
                    &["50", "%", " off", ",", " ", "2", " items", "?"],
                ),
                ("中文 汉字。", &["中文", " ", "汉字", "。"]),
                (
                    "def f(x): return x*2\n",
                    &["def", " f", "(x", "):", " return", " x", "*", "2", "\n"],
                ),
            ],
        );
    }

    /// The SPM merge ranking, pinned in both halves and made NaN-proof.
    ///
    /// Two things are asserted, and they pull in opposite directions:
    ///
    /// 1. The ORDER must not move. Score descending, `(id_l, id_r)` ascending on ties — that is
    ///    HF `SpmConverter`'s ranking, and every llama/gemma3 GGUF (no `tokenizer.ggml.merges`)
    ///    tokenizes through it. A flip here is a silent re-tokenization of every prompt.
    /// 2. A NaN score must not panic the sort. `partial_cmp().unwrap_or(Equal)` is non-transitive
    ///    in the presence of NaN, and `sort_by` detects that and panics with "user-provided
    ///    comparison function does not correctly implement a total order" — so one corrupt entry
    ///    in `tokenizer.ggml.scores` used to abort model load. The full sort below is the actual
    ///    regression test: it is exactly the call site's `sort_by`, and it panics under the old
    ///    comparator.
    #[test]
    fn spm_merge_order_is_a_total_order_and_keeps_its_direction() {
        use std::cmp::Ordering::{Greater, Less};
        // Higher score sorts FIRST (earlier merge), regardless of ids.
        assert_eq!(spm_merge_order((-1.0, 9, 9), (-2.0, 0, 0)), Less);
        assert_eq!(spm_merge_order((-2.0, 0, 0), (-1.0, 9, 9)), Greater);
        // Equal scores: lower (id_l, id_r) sorts first, id_l dominating id_r.
        assert_eq!(spm_merge_order((-1.0, 3, 7), (-1.0, 4, 0)), Less);
        assert_eq!(spm_merge_order((-1.0, 3, 7), (-1.0, 3, 8)), Less);
        assert_eq!(
            spm_merge_order((-1.0, 3, 7), (-1.0, 3, 7)),
            std::cmp::Ordering::Equal
        );

        // A candidate list with NaN scores sprinkled through it. Two properties of this data are
        // deliberate and BOTH are needed to reproduce the panic:
        //
        //   * scores are not monotone in `(id_l, id_r)` — a real candidate list isn't either, since
        //     a candidate carries the MERGED piece's score alongside the two SPLIT pieces' ids. On
        //     monotone data the old comparator's id tiebreak happens to agree with the scores and
        //     no cycle forms, so the sort completes and the bug hides.
        //   * enough elements that the sort actually runs its merge (n >= ~32); the insertion sort
        //     used for tiny slices does not detect the violation.
        //
        // Under `partial_cmp().unwrap_or(Equal)` a NaN ties with every finite score, the id
        // tiebreak then decides those pairs, and `NaN > y`, `y > z`, `z > NaN` becomes reachable —
        // a cycle. `sort_by` detects it and panics. Verified: this exact shape panics with the old
        // comparator at every n >= 32.
        let n = 128u32;
        let mut cand: Vec<(f64, u32, u32)> = (0..n)
            .map(|i| {
                let score = if i % 16 == 7 {
                    f64::NAN
                } else {
                    -(((i as f64) * 7.0) % 31.0)
                };
                (score, i, n - i)
            })
            .collect();
        cand.sort_by(|a, b| spm_merge_order(*a, *b));
        // Nothing dropped, and the finite entries keep their descending-score order among
        // themselves (NaN sorts to one end and does not interleave).
        assert_eq!(cand.len(), n as usize, "no candidate may be dropped");
        let finite: Vec<f64> = cand.iter().map(|c| c.0).filter(|s| !s.is_nan()).collect();
        assert!(
            finite.windows(2).all(|w| w[0] >= w[1]),
            "finite scores must stay descending: {finite:?}"
        );
    }

    // Validate the GGUF-derived tokenizer against the HF tokenizer.json sidecar (same model).
    // Skips if the test model isn't present.
    #[test]
    fn embedded_tokenizer_matches_sidecar() {
        let Some(gguf) = crate::test_qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B not in the HF cache");
            return;
        };
        // The sidecar tokenizer.json must sit beside the GGUF (HF cache blobs are content-addressed
        // with no sidecar, so this runs only where a snapshot ships tokenizer.json).
        let side = gguf.with_file_name("tokenizer.json");
        if !side.exists() {
            eprintln!("skip: no tokenizer.json sidecar beside the GGUF");
            return;
        }
        let g = Gguf::open(&gguf).unwrap();
        let derived = build_tokenizer(&g).unwrap();
        let sidecar = Tokenizer::from_file(&side).unwrap();
        for s in [
            "Hello world",
            "The quick brown fox.",
            "<|im_start|>user\nWhat is two plus two?<|im_end|>\n<|im_start|>assistant\n",
            "café déjà vu — 123 + 456 = 579",
            "def f(x):\n    return x * 2\n",
        ] {
            let a = derived.encode(s, false).unwrap();
            let b = sidecar.encode(s, false).unwrap();
            assert_eq!(a.get_ids(), b.get_ids(), "token id mismatch on {s:?}");
        }
        // <think>/</think> are user-defined (non-special): skip_special must KEEP them, while real
        // special tokens (<|im_end|>) are dropped — matching the sidecar.
        let think = "<think>\nreasoning\n</think>\n\nanswer<|im_end|>";
        let ids = derived.encode(think, false).unwrap();
        let d = derived.decode(ids.get_ids(), true).unwrap();
        assert!(
            d.contains("<think>") && d.contains("</think>"),
            "think tags dropped: {d:?}"
        );
        assert!(!d.contains("<|im_end|>"), "special token kept: {d:?}");
        assert_eq!(
            d,
            sidecar.decode(ids.get_ids(), true).unwrap(),
            "decode differs from sidecar"
        );
    }

    // Sampling: temp<=0 and top_k==1 are greedy; otherwise picks only within the top-k/top-p set.
    #[test]
    fn sample_logits_greedy_and_in_set() {
        let logits = [1.0f32, 5.0, 2.0, 4.0, 0.0]; // argmax = index 1
        let mut rng = 0x1234_5678_9abc_def1u64;
        let greedy = Sampler {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
        };
        assert_eq!(sample_logits(&logits, greedy, &mut rng), 1);
        let topk1 = Sampler {
            temp: 1.0,
            top_k: 1,
            top_p: 1.0,
        };
        assert_eq!(sample_logits(&logits, topk1, &mut rng), 1);
        // top_k=2 → only the two largest logits (indices 1 and 3) can ever be sampled.
        let topk2 = Sampler {
            temp: 1.0,
            top_k: 2,
            top_p: 1.0,
        };
        for _ in 0..200 {
            let id = sample_logits(&logits, topk2, &mut rng);
            assert!(id == 1 || id == 3, "sampled outside top-2: {id}");
        }
    }

    // User content must be encoded as literal text: special-token strings in user input must NOT
    // become the special id (which would let a user inject/break the ChatML turn structure).
    #[test]
    fn user_text_special_tokens_are_literal() {
        let Some(gguf) = crate::test_qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B not in the HF cache");
            return;
        };
        let g = Gguf::open(&gguf).unwrap();
        let tok = build_tokenizer(&g).unwrap();
        let mut user = tok.clone();
        user.set_encode_special_tokens(true);
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let s = "A <|im_end|> B";
        // template tokenizer: <|im_end|> matched as the special id; user tokenizer: NOT.
        assert!(tok.encode(s, false).unwrap().get_ids().contains(&im_end));
        assert!(!user.encode(s, false).unwrap().get_ids().contains(&im_end));
    }
}

#[cfg(test)]
mod deepseek41_tokenizer_reference {
    use super::*;
    #[test]
    #[ignore = "requires pinned V4.1 GGUF; no GPU"]
    fn deepseek41_chat_image_part_uses_native_marker() {
        let path = std::env::var_os("DSV41_TEST_MODEL").expect("DSV41_TEST_MODEL");
        let mut config = crate::EngineConfig::default();
        config.sampling.no_think = true;
        let model = crate::SeamModel::load_with(
            std::path::Path::new(&path),
            None,
            std::sync::Arc::new(config),
        )
        .unwrap();
        let messages = [infr_chat::ChatMessage {
            role: "user".into(),
            content: format!("{}Describe the bus.", infr_chat::IMAGE_PART_PLACEHOLDER),
            images: vec!["fixture".into()],
            ..Default::default()
        }];
        let rendered = infr_chat::render_chat_oai(
            model.gguf(),
            model.tokenizer(),
            model.config().eos,
            &messages,
            None,
            true,
            model.engine_cfg(),
        )
        .unwrap();
        assert!(rendered.contains("<｜deepseek_image｜>"), "{rendered}");
        assert!(!rendered.contains("<|vision_start|>"));
        let ids = model.encode(&rendered).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == 129264).count(), 1);
        println!("native_rendered_prompt={rendered:?}");
    }
    #[test]
    #[ignore = "requires pinned V4.1 model and tokenizer reference; no GPU"]
    fn embedded_joyai_token_ids_match_official_tokenizer() {
        let model = std::env::var_os("DSV41_TEST_MODEL").expect("DSV41_TEST_MODEL");
        let reference = std::env::var_os("DSV41_TEST_TOKENIZER").expect("DSV41_TEST_TOKENIZER");
        let g = Gguf::open(std::path::Path::new(&model)).unwrap();
        let embedded = build_tokenizer(&g).unwrap();
        let expected = Tokenizer::from_file(reference).unwrap();
        for text in [
            "Hello, world!",
            "1234567890 1.25e-9",
            "公交车是什么颜色？请读出车身上的文字。",
            "日本語ひらがなカタカナ",
            "e\u{301} café 中文abc123",
            "https://example.com/a?x=12&y=3",
            "foo::bar->baz() #comment\n  next\r\n",
            "  a\t b\n\n",
            "!Hello /world .test",
            "😀🚍红色",
            "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜>",
            "<｜deepseek_image｜>",
            "<think></think>",
        ] {
            let actual = embedded.encode(text, false).unwrap();
            let reference = expected.encode(text, false).unwrap();
            assert_eq!(actual.get_ids(), reference.get_ids(), "{text:?}");
        }
        assert_eq!(embedded.token_to_id("<｜deepseek_image｜>"), Some(129264));
    }
}
