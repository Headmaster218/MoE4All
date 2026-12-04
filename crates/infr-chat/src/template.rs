//! Chat-template rendering: turn `(role, content)` messages into a prompt string via the GGUF's
//! embedded `tokenizer.chat_template` (a Jinja2 string). The single source of truth — every prompt
//! path funnels through [`render_chat_jinja`].

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use infr_core::config::{Config, ReasoningEffort};
use infr_core::loader::MetaValue;
use infr_core::WeightSource; // brings `Gguf::metadata()` into scope
use infr_gguf::Gguf;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::{ChatMessage, ChatTemplateOptions, IMAGE_PART_PLACEHOLDER, VISION_MARKER};

/// Compiled-environment cache keyed by the raw template source. A GGUF's chat template never
/// changes across a process, but `serve` re-renders it on every request/turn — building the
/// minijinja `Environment` and re-parsing the (often large, HF tool-calling) template each time is
/// pure waste. Keyed by source so distinct templates don't collide; entry count is bounded by the
/// number of distinct templates loaded (one per model), so no eviction is needed.
struct CachedTemplate {
    env: minijinja::Environment<'static>,
    supports_effort: bool,
    supports_preserve_thinking: bool,
}

type SharedEnv = Arc<CachedTemplate>;
static ENV_CACHE: LazyLock<Mutex<HashMap<String, SharedEnv>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Instruction budget for ONE render ([`minijinja::Environment::set_fuel`], per-render, not
/// per-process).
///
/// The chat template is UNTRUSTED INPUT: it arrives as `tokenizer.chat_template` inside a GGUF
/// somebody published, and infr executes it on every prompt. Unbounded, a template that loops —
/// `{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}` is 10^10
/// instructions — pins a core forever on the FIRST prompt. Under `infr serve` that render happens
/// in a `spawn_blocking` while the request still holds its `--parallel` slot permit, so the hang
/// also costs a generation slot that never comes back. (minijinja's own 100_000-element cap on
/// `range()` does not help: nested loops multiply, and macro recursion sidesteps it entirely.)
///
/// 100M is picked from measured consumption of the real templates this repo renders — Llama-3.x
/// (`tojson(indent=4)`, list slicing), Qwen3/Qwen3.6 tool-calling, and gemma-4's, the worst of the
/// bunch because it runs a backward pre-scan over prior messages FOR each message and so costs
/// ~3.5·n² for n messages:
///
/// | render                                    | fuel used  | margin  |
/// | ----------------------------------------- | ---------- | ------- |
/// | 2 messages, no tools (any template)       |    150-420 | ~250000x |
/// | 2 messages, 16 tools (gemma-4, worst)     |     10_071 |   ~9900x |
/// | 100 turns, 16 tools (gemma-4, worst)      |    181_440 |    ~550x |
/// | 1000 turns, 32 tools (gemma-4, worst)     | 14_336_388 |      ~7x |
/// | 4001 messages, 64 tools (gemma-4, worst)  | 56_672_684 |    ~1.8x |
///
/// The bottom row is a 276 KiB prompt — past any context window infr serves — and it still renders.
/// The ceiling is also self-limiting in wall-clock terms: minijinja runs ~90M instructions/sec in
/// release, so a render that actually exhausts 100M fuel has already burned a full CPU-second
/// building a PROMPT, which is itself the pathology, not the work.
///
/// Symptom when the limit IS hit: `tmpl.render` returns `minijinja::Error` with
/// `ErrorKind::OutOfFuel` ("ran out of fuel"), which [`render_core`] wraps as
/// [`TemplateError::Render`] — so `serve` answers with the template error message and `infr run`
/// falls back to [`chatml`](crate::chatml), exactly as for any other malformed template. Nothing
/// hangs and no slot leaks.
pub(crate) const CHAT_TEMPLATE_FUEL: u64 = 100_000_000;

/// Marks explicit template input validation, distinct from a broken template's runtime errors.
#[derive(Debug)]
struct TemplateInputError;

impl std::fmt::Display for TemplateInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid chat template input")
    }
}

impl std::error::Error for TemplateInputError {}

fn invalid_input_error(message: impl Into<String>) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message.into())
        .with_source(TemplateInputError)
}

/// HF's generation blocks annotate assistant-token masks; inference renders their body normally.
/// Map them to transparent blocks, preserving whitespace control. Skip quoted expressions,
/// comments and raw bodies so text that merely mentions a tag is never rewritten.
fn inference_template(source: &str) -> String {
    let mut output = String::with_capacity(source.len());
    let mut cursor = 0;
    let mut raw = false;
    while let Some(relative) = source[cursor..].find('{') {
        let start = cursor + relative;
        output.push_str(&source[cursor..start]);
        let (close, quoted) = match source.as_bytes().get(start + 1) {
            Some(b'%') => ("%}", !raw),
            Some(b'{') if !raw => ("}}", true),
            Some(b'#') if !raw => ("#}", false),
            _ => {
                output.push('{');
                cursor = start + 1;
                continue;
            }
        };
        let mut end = start + 2;
        let mut quote = None;
        let bytes = source.as_bytes();
        while end + 1 < bytes.len() {
            if let Some(q) = quote {
                if bytes[end] == b'\\' {
                    end += 2;
                    continue;
                }
                if bytes[end] == q {
                    quote = None;
                }
            } else if bytes[end..].starts_with(close.as_bytes()) {
                break;
            } else if quoted && matches!(bytes[end], b'\'' | b'"') {
                quote = Some(bytes[end]);
            }
            end += 1;
        }
        if end + 1 >= bytes.len() {
            output.push_str(&source[start..]);
            return output; // Let MiniJinja report the original malformed tag.
        }
        let body = &source[start + 2..end];
        let tag = body.trim().trim_matches(['-', '+']).trim();
        if raw && tag != "endraw" {
            // Raw text can contain an unmatched tag opener before its real endraw marker.
            output.push('{');
            cursor = start + 1;
            continue;
        }
        let replacement = if close == "%}" {
            match (raw, tag) {
                (false, "raw") => {
                    raw = true;
                    None
                }
                (true, "endraw") => {
                    raw = false;
                    None
                }
                (false, "generation") => Some(("generation", "if true")),
                (false, "endgeneration") => Some(("endgeneration", "endif")),
                _ => None,
            }
        } else {
            None
        };
        output.push_str(&source[start..start + 2]);
        if let Some((from, to)) = replacement {
            output.push_str(&body.replacen(from, to, 1));
        } else {
            output.push_str(body);
        }
        output.push_str(close);
        cursor = end + 2;
    }
    output.push_str(&source[cursor..]);
    output
}

/// Build a minijinja `Environment` with the full infr jinja surface (pycompat, `raise_exception`,
/// `strftime_now`, `tojson` with `indent=`), a [`CHAT_TEMPLATE_FUEL`] execution bound, and the
/// given chat template compiled under `"chat"`.
fn build_env(template: &str) -> Result<minijinja::Environment<'static>, minijinja::Error> {
    let mut env = minijinja::Environment::new();
    // Bound the render before anything else — see CHAT_TEMPLATE_FUEL for why an untrusted template
    // must never be handed an unbounded interpreter. The tracker is created per render, so the
    // budget is not consumed across the cached environment's lifetime.
    env.set_fuel(Some(CHAT_TEMPLATE_FUEL));
    // HF chat templates lean on Python str/dict/list methods (`.get`, `.items`, `.strip`, …) that
    // minijinja core doesn't implement — pycompat supplies them (e.g. gemma4's tool-calling template).
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(invalid_input_error(msg))
        },
    );
    // `strftime_now(format)` — llama.cpp-minja parity: Llama-3.x templates stamp
    // `Today Date: {{ strftime_now("%d %b %Y") }}` (guarded by `is defined`, so defining it
    // switches those templates from their hardcoded fallback date to the real one).
    env.add_function("strftime_now", |fmt: String| {
        chrono::Local::now().format(&fmt).to_string()
    });
    // `tojson` with the optional `indent=` kwarg (Llama-3.x uses `tojson(indent=4)` for the tool
    // definitions; Qwen-family uses the bare compact form). Not minijinja's built-in `json` filter:
    // that one HTML-escapes (`<` → `<`), which llama.cpp/HF renders don't.
    env.add_filter(
        "tojson",
        |v: minijinja::Value,
         kwargs: minijinja::value::Kwargs|
         -> Result<String, minijinja::Error> {
            let indent: Option<usize> = kwargs.get("indent")?;
            kwargs.assert_all_used()?;
            let out = match indent {
                Some(n) => {
                    let pad = " ".repeat(n);
                    let fmt = serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes());
                    let mut buf = Vec::new();
                    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
                    serde::Serialize::serialize(&v, &mut ser)
                        .ok()
                        .and_then(|()| String::from_utf8(buf).ok())
                }
                None => serde_json::to_string(&v).ok(),
            };
            // Unserializable values degrade to "null" (pre-existing lenient behavior).
            Ok(out.unwrap_or_else(|| "null".to_owned()))
        },
    );
    env.add_template_owned("chat", inference_template(template))?;
    Ok(env)
}

/// Fetch (or build + cache) the compiled `Environment` for `template`.
///
/// ONE lock acquisition covers both the lookup and the insert. Split across two (get, drop, build,
/// re-lock, insert) the miss path is a race: under `serve --parallel N` the first N requests for a
/// freshly loaded model arrive together, all miss, all parse the (16 KiB, for gemma-4) template, and
/// the last insert overwrites the rest — N-1 parses thrown away, and N distinct `Arc`s briefly
/// handed out for what is documented to be a shared compiled environment.
///
/// The cost of holding the lock across the fallible `build_env` is that concurrent FIRST renders
/// serialize behind one parse. That is the intended trade: it happens once per distinct template
/// (i.e. once per model, per process) and one parse is precisely what the shared cache exists to
/// buy. `entry().or_insert_with` cannot express this — the closure has no way to return the
/// `minijinja::Error` a malformed template produces, and swallowing it would cache a bad
/// environment or panic — so the check-then-insert stays explicit inside a single `lock()` scope.
fn cached_env(template: &str) -> Result<SharedEnv, minijinja::Error> {
    let mut cache = ENV_CACHE.lock().unwrap();
    if let Some(env) = cache.get(template) {
        return Ok(env.clone());
    }
    let env = build_env(template)?;
    // MiniJinja's static analysis reparses the source. Do it once per cached template, not twice
    // on every render (and again for the stable prefix) during a conversation.
    let variables = env.get_template("chat")?.undeclared_variables(false);
    let env = Arc::new(CachedTemplate {
        env,
        supports_effort: variables.contains("reasoning_effort"),
        supports_preserve_thinking: variables.contains("preserve_thinking"),
    });
    cache.insert(template.to_owned(), env.clone());
    Ok(env)
}

/// Why a chat-template render failed — so serve/CLI callers can surface the ACTUAL jinja error
/// (e.g. a template construct the renderer doesn't support) instead of a generic "no template".
#[derive(Debug)]
pub enum TemplateError {
    /// The GGUF has no `tokenizer.chat_template` metadata at all.
    NoTemplate,
    /// The embedded template failed to parse or render (the minijinja error says why).
    Render(minijinja::Error),
    /// The flattened OpenAI content parts lost or gained an image marker.
    Vision(String),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemplateError::NoTemplate => {
                write!(f, "model GGUF has no `tokenizer.chat_template`")
            }
            TemplateError::Render(e) => write!(f, "chat template failed to render: {e:#}"),
            TemplateError::Vision(e) => write!(f, "invalid multimodal chat content: {e}"),
        }
    }
}

impl std::error::Error for TemplateError {}

impl TemplateError {
    /// Only explicit input validation becomes an API input error. Syntax errors, fuel exhaustion
    /// and unrelated template runtime errors remain server errors, even if also InvalidOperation.
    pub fn is_invalid_input(&self) -> bool {
        let Self::Render(error) = self else {
            return matches!(self, Self::Vision(_));
        };
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(error) = source {
            if error.is::<TemplateInputError>() {
                return true;
            }
            source = error.source();
        }
        false
    }
}

/// THE jinja chat renderer — turns `(role, content)` messages into a prompt via the GGUF's embedded
/// `tokenizer.chat_template`. Template handling (pycompat, `enable_thinking`, bos/eos, tools) lives
/// here so every caller (single-turn, multi-turn, CPU + GPU backends) shares it. Returns `None` if
/// there's no template or it fails to render (caller falls back to [`chatml`]).
///
/// `cfg` supplies thinking controls (`sampling.no_think`, `reasoning_effort`, `preserve_thinking`)
/// and `debug.chat`. It is a BORROWED parameter rather than a field on a renderer
/// struct because `infr-chat` deliberately owns no state at all (no model, no backend, no cache
/// beyond the compiled-template memo): every entry point here is a pure function of its inputs, and
/// the config is one of those inputs. Callers that DO own a renderer — `SeamModel`,
/// `infr_llama::chat::OaiRenderer` — hold the `Arc<Config>` and hand out a borrow (§5, R6).
pub fn render_chat_jinja(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: u32,
    messages: &[(&str, &str)],
    add_generation_prompt: bool,
    cfg: &Config,
) -> Option<String> {
    let msgs: Vec<Value> = messages
        .iter()
        .map(|(r, c)| serde_json::json!({ "role": r, "content": c }))
        .collect();
    render_core(
        gguf,
        tokenizer,
        eos,
        msgs,
        Value::Null,
        add_generation_prompt,
        cfg,
        &ChatTemplateOptions::default(),
    )
    .ok()
}

/// Render OpenAI-shaped [`ChatMessage`]s (full multi-turn history WITH tool calls + results) plus an
/// optional `tools` spec through the GGUF's embedded chat template. This is the tool-calling entry
/// point: the model's OWN template renders the tool definitions and wraps prior `tool_calls` /
/// `tool` results in its native format — so infr never hardcodes a per-model tool syntax.
///
/// `tools` is the request's OpenAI `tools` array (`[{type:"function", function:{name, parameters}}]`)
/// or `None`. Assistant `tool_calls` are emitted as `{type:"function", function:{name, arguments}}`
/// with `arguments` as a JSON object (templates `| tojson` it).
///
/// Errors carry the real cause ([`TemplateError`]) so serve can return the render error message
/// instead of a bare 500.
#[allow(clippy::too_many_arguments)]
pub fn render_chat_oai(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: u32,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_oai_with_options(
        gguf,
        tokenizer,
        eos,
        messages,
        tools,
        add_generation_prompt,
        cfg,
        &ChatTemplateOptions::default(),
    )
}

/// Render with request-local controls layered over the process defaults.
#[allow(clippy::too_many_arguments)]
pub fn render_chat_oai_with_options(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: u32,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    cfg: &Config,
    options: &ChatTemplateOptions,
) -> Result<String, TemplateError> {
    for (index, message) in messages.iter().enumerate() {
        let markers = message.content.matches(IMAGE_PART_PLACEHOLDER).count();
        if markers != message.images.len() {
            return Err(TemplateError::Vision(format!(
                "message #{index} has {markers} image marker(s) but {} payload(s)",
                message.images.len()
            )));
        }
    }
    let msgs: Vec<Value> = messages.iter().map(message_to_json).collect();
    let tools = tools.cloned().unwrap_or(Value::Null);
    let rendered = render_core(
        gguf,
        tokenizer,
        eos,
        msgs,
        tools,
        add_generation_prompt,
        cfg,
        options,
    )?;
    Ok(rendered.replace(IMAGE_PART_PLACEHOLDER, VISION_MARKER))
}

/// Build the template's per-message dict, preserving the tool round-trip fields the HF chat templates
/// read (`tool_calls`, `tool_call_id`, `name`).
fn message_to_json(m: &ChatMessage) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), m.role.clone().into());
    obj.insert("content".into(), m.content.clone().into());
    if let Some(reasoning) = &m.reasoning_content {
        obj.insert("reasoning_content".into(), reasoning.clone().into());
    }
    if let Some(calls) = &m.tool_calls {
        let arr: Vec<Value> = calls
            .iter()
            .map(|c| {
                serde_json::json!({
                    "type": "function",
                    "function": { "name": c.name, "arguments": tool_arguments_object(&c.arguments) },
                })
            })
            .collect();
        obj.insert("tool_calls".into(), Value::Array(arr));
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".into(), id.clone().into());
    }
    if let Some(name) = &m.name {
        obj.insert("name".into(), name.clone().into());
    }
    Value::Object(obj)
}

/// HF/Qwen chat templates iterate a call's arguments as key/value pairs (`arguments|items`), so the
/// value MUST be a mapping. A replayed `tool_calls[].function.arguments` can arrive as a JSON string
/// (OpenAI's wire form), or — from a lenient client — an array/scalar; rendering those throws
/// "cannot convert value into pairs" and fails the whole turn. Coerce to an object here: parse a
/// string body, keep an object as-is, and fall back to `{}` for anything that is not a mapping.
fn tool_arguments_object(arguments: &Value) -> Value {
    match arguments {
        Value::Object(_) => arguments.clone(),
        Value::String(s) => serde_json::from_str::<Value>(s)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| Value::Object(serde_json::Map::new())),
        _ => Value::Object(serde_json::Map::new()),
    }
}

fn qwen35_reasoning_instruction(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Low => {
            "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
        }
        ReasoningEffort::Medium => {
            "Reasoning effort is set to medium. Use a balanced amount of reasoning, checking the main steps and key assumptions without unnecessary exploration."
        }
        ReasoningEffort::High => {
            "Reasoning effort is set to high. Think carefully through the task, validate key assumptions and intermediate steps, and prioritize correctness and clarity."
        }
        ReasoningEffort::Xhigh => {
            "Reasoning effort is set to xhigh. Think deeply through the task, verify intermediate steps, consider plausible alternatives, and resolve ambiguities before answering."
        }
        ReasoningEffort::Max => {
            "Reasoning effort is set to max. Use maximum reasoning effort: explore the task thoroughly, verify intermediate steps and edge cases, compare plausible alternatives, and prioritize correctness over speed."
        }
    }
}

fn prepend_system_instruction(messages: &mut Vec<Value>, instruction: &str) {
    let initial_system = messages
        .first_mut()
        .and_then(Value::as_object_mut)
        .filter(|message| {
            message
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| role == "system" || role == "developer")
        });
    if let Some(message) = initial_system {
        if let Some(content) = message.get("content").and_then(Value::as_str) {
            let merged = if content.trim().is_empty() {
                instruction.to_owned()
            } else {
                format!("{instruction}\n\n{content}")
            };
            message.insert("content".into(), merged.into());
            return;
        }
    }
    messages.insert(
        0,
        serde_json::json!({"role": "system", "content": instruction}),
    );
}

/// Qwen3.8's shipped template validates `reasoning_effort` ITSELF and accepts only
/// `low | medium | xhigh` ("Unexpected reasoning effort … Supported types are xhigh (default),
/// medium, and low"). OpenAI's `high` — the level most clients send by default — and `max` have no
/// local rung, so they snap to the nearest supported one (xhigh) instead of failing every render.
fn adapt_qwen4_reasoning_effort(
    architecture: Option<&str>,
    template_supports_effort: bool,
    options: &mut ChatTemplateOptions,
) {
    if !template_supports_effort || architecture != Some("qwen4exp") {
        return;
    }
    options.reasoning_effort = match options.reasoning_effort {
        Some(ReasoningEffort::High | ReasoningEffort::Max) => Some(ReasoningEffort::Xhigh),
        other => other,
    };
}

fn adapt_qwen35_reasoning_effort(
    architecture: Option<&str>,
    template_supports_effort: bool,
    messages: &mut Vec<Value>,
    options: &mut ChatTemplateOptions,
) {
    let qwen35 =
        architecture.is_some_and(|architecture| matches!(architecture, "qwen35" | "qwen35moe"));
    if !qwen35 || template_supports_effort {
        return;
    }
    let Some(effort) = options.reasoning_effort.take() else {
        return;
    };
    // Qwen3.5/3.6's released local template exposes only enable_thinking. Its hosted APIs map
    // effort choices back to that boolean, so local weights need a prompt-level instruction to
    // make the selected strength meaningful. Keep no-think behavior identical to Qwen3.8: an
    // effort accompanying enable_thinking=false adds no instruction.
    if options.enable_thinking != Some(false) {
        prepend_system_instruction(messages, qwen35_reasoning_instruction(effort));
    }
}

/// Core renderer over a GGUF: pull the template + bos/eos out of the metadata, then delegate to
/// [`render_template`]. Shared by every entry point so template handling lives in ONE place.
#[allow(clippy::too_many_arguments)]
fn render_core(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: u32,
    mut msgs: Vec<Value>,
    tools: Value,
    add_generation_prompt: bool,
    cfg: &Config,
    options: &ChatTemplateOptions,
) -> Result<String, TemplateError> {
    let template = gguf
        .metadata()
        .str("tokenizer.chat_template")
        .ok_or(TemplateError::NoTemplate)?;
    // BOS: use the metadata id if present, else fall back to the tokenizer's own BOS token — never
    // a hardcoded id (the old `2` default is EOS for Llama-family GGUFs, so a missing-metadata
    // model would inject the EOS string at the prompt head).
    let bos = gguf
        .metadata()
        .get("tokenizer.ggml.bos_token_id")
        .and_then(MetaValue::as_u64)
        .and_then(|id| tokenizer.id_to_token(id as u32))
        .unwrap_or_default();
    let eos_s = tokenizer.id_to_token(eos).unwrap_or_default();
    // Thinking is ON by default for every model whose template supports it — the key is simply
    // ignored by non-thinking templates, and thinking-capable models (Qwen3, Qwen3.5)
    // then behave the same under `infr run`/`serve` regardless of what their template's own
    // default is (Qwen3.5 defaults itself OFF via `enable_thinking is defined and is true`).
    let mut options = options.resolve(cfg);
    let requested_reasoning_effort = options.reasoning_effort.is_some();
    let template_env = cached_env(template).map_err(TemplateError::Render)?;
    adapt_qwen35_reasoning_effort(
        gguf.metadata().str("general.architecture"),
        template_env.supports_effort,
        &mut msgs,
        &mut options,
    );
    adapt_qwen4_reasoning_effort(
        gguf.metadata().str("general.architecture"),
        template_env.supports_effort,
        &mut options,
    );
    match render_template_with_options(
        template,
        msgs,
        tools,
        &bos,
        &eos_s,
        add_generation_prompt,
        &options,
    ) {
        Ok(s) => {
            if cfg.debug.chat {
                tracing::info!("[chat-template] rendered:\n{s}\n[/chat-template]");
            }
            Ok(s)
        }
        Err(e) => {
            if cfg.debug.chat || requested_reasoning_effort || options.preserve_thinking.is_some() {
                tracing::warn!("[chat-template] render error: {e:#}");
            }
            Err(TemplateError::Render(e))
        }
    }
}

/// Render a raw chat-template STRING with the full infr jinja environment (pycompat,
/// `raise_exception`, `tojson` with `indent=`, `strftime_now`) and prompt context (`messages`,
/// `tools`, bos/eos, `enable_thinking`). This is the GGUF-free seam — [`render_core`] wraps it, and
/// template-compat regression tests feed known templates (e.g. Llama-3.x) straight through it.
#[allow(clippy::too_many_arguments)]
pub fn render_template(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Result<String, minijinja::Error> {
    render_template_with_options(
        template,
        msgs,
        tools,
        bos_token,
        eos_token,
        add_generation_prompt,
        &ChatTemplateOptions {
            enable_thinking: Some(enable_thinking),
            ..Default::default()
        },
    )
}

/// Render model-native controls without assigning a universal reasoning default. In particular,
/// omit absent keys instead of inserting null: Jinja's `default` / `is undefined` depend on it.
/// A template that does not reference an explicitly requested effort must fail, not silently
/// pretend to implement effort levels. The template validates its own accepted level subset.
#[allow(clippy::too_many_arguments)]
pub fn render_template_with_options(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    options: &ChatTemplateOptions,
) -> Result<String, minijinja::Error> {
    let env = cached_env(template)?;
    let tmpl = env
        .env
        .get_template("chat")
        .expect("template was just added under this name");
    if options.reasoning_effort.is_some() && !env.supports_effort {
        return Err(invalid_input_error(
            "this model's chat template does not support reasoning_effort",
        ));
    }
    if options.preserve_thinking.is_some() && !env.supports_preserve_thinking {
        return Err(invalid_input_error(
            "this model's chat template does not support preserve_thinking",
        ));
    }
    let mut ctx = serde_json::Map::new();
    ctx.insert("messages".into(), Value::Array(msgs));
    ctx.insert("tools".into(), tools);
    ctx.insert("add_generation_prompt".into(), add_generation_prompt.into());
    ctx.insert("bos_token".into(), bos_token.into());
    ctx.insert("eos_token".into(), eos_token.into());
    if let Some(enabled) = options.enable_thinking {
        ctx.insert("enable_thinking".into(), enabled.into());
    }
    if let Some(effort) = options.reasoning_effort {
        ctx.insert("reasoning_effort".into(), effort.to_string().into());
    }
    if let Some(preserve) = options.preserve_thinking {
        ctx.insert("preserve_thinking".into(), preserve.into());
    }
    tmpl.render(serde_json::Value::Object(ctx))
}

/// Single user turn through [`render_chat_jinja`] (`add_generation_prompt=true`). Shared by the GPU
/// and CPU one-shot paths so an instruct model answers coherently.
pub fn render_chat_user(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: u32,
    user: &str,
    cfg: &Config,
) -> Option<String> {
    render_chat_jinja(gguf, tokenizer, eos, &[("user", user)], true, cfg)
}

#[cfg(test)]
mod template_tests {
    use super::*;

    /// The Qwen3.8 template renders a call's arguments with `arguments|items`; a non-object value
    /// (a JSON string, array, or scalar replayed by a lenient client) used to abort the whole turn
    /// with "cannot convert value into pairs" (measured on Qwen3.8-Flash-Next-AD, req 225/226).
    /// `message_to_json` must hand the template a mapping regardless of the inbound shape.
    #[test]
    fn replayed_tool_arguments_are_coerced_to_an_object_for_items_templates() {
        let template = "{% for m in messages %}{% if m.tool_calls %}{% for tc in m.tool_calls %}\
{% for k, v in tc.function.arguments|items %}{{ k }}={{ v }};{% endfor %}{% endfor %}{% endif %}{% endfor %}";
        let render = |arguments: Value| {
            let msg = ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::ToolCall {
                    name: "tap".into(),
                    arguments,
                }]),
                ..Default::default()
            };
            render_template(
                template,
                vec![message_to_json(&msg)],
                Value::Null,
                "",
                "",
                false,
                true,
            )
        };
        // Object arguments pass through unchanged.
        assert_eq!(render(serde_json::json!({"x": 100})).unwrap(), "x=100;");
        // A JSON-string body is parsed back into the object the template can iterate.
        assert_eq!(
            render(Value::String(r#"{"x":100}"#.into())).unwrap(),
            "x=100;"
        );
        // Non-object shapes no longer crash the render; they degrade to an empty argument list.
        for bad in [
            Value::String("not json".into()),
            serde_json::json!([1, 2]),
            serde_json::json!(7),
            Value::Null,
        ] {
            assert_eq!(render(bad).unwrap(), "");
        }
    }

    /// The Qwen3.8 template accepts only low/medium/xhigh; OpenAI's `high` and `max` must reach it
    /// as xhigh or every such request fails to render (measured: `reasoning.effort: "high"` on
    /// Qwen3.8-Flash-Next returned 400 "Unexpected reasoning effort high").
    #[test]
    fn qwen4_effort_snaps_openai_levels_onto_the_template_set() {
        for (requested, expected) in [
            (ReasoningEffort::High, Some(ReasoningEffort::Xhigh)),
            (ReasoningEffort::Max, Some(ReasoningEffort::Xhigh)),
            (ReasoningEffort::Medium, Some(ReasoningEffort::Medium)),
            (ReasoningEffort::Low, Some(ReasoningEffort::Low)),
            (ReasoningEffort::Xhigh, Some(ReasoningEffort::Xhigh)),
        ] {
            let mut options = ChatTemplateOptions {
                reasoning_effort: Some(requested),
                ..Default::default()
            };
            adapt_qwen4_reasoning_effort(Some("qwen4exp"), true, &mut options);
            assert_eq!(options.reasoning_effort, expected, "{requested:?}");
        }
        // A template without the variable keeps the request for the qwen35/other adapters to see.
        let mut options = ChatTemplateOptions {
            reasoning_effort: Some(ReasoningEffort::High),
            ..Default::default()
        };
        adapt_qwen4_reasoning_effort(Some("qwen4exp"), false, &mut options);
        assert_eq!(options.reasoning_effort, Some(ReasoningEffort::High));
        // Another architecture is not touched.
        adapt_qwen4_reasoning_effort(Some("llama"), true, &mut options);
        assert_eq!(options.reasoning_effort, Some(ReasoningEffort::High));
    }

    #[test]
    fn generation_annotations_render_the_same_body_and_whitespace() {
        for (source, expected) in [
            ("A {% generation %}B{{ 2 }}{% endgeneration %} C", "A B2 C"),
            (
                "A \n{%- generation -%}\n B \n{%- endgeneration -%}\n C",
                "ABC",
            ),
            (
                "{% for n in [1, 2] %}{% generation %}{{ n }}{% endgeneration %}{% endfor %}",
                "12",
            ),
        ] {
            let env = build_env(source).unwrap();
            assert_eq!(
                env.get_template("chat").unwrap().render(()).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn generation_text_in_strings_comments_and_raw_blocks_is_unchanged() {
        let source = "{{ '{% generation %}' }}{# {% generation %} #}{% raw %}{% generation %}{% endgeneration %}{% endraw %}";
        assert_eq!(inference_template(source), source);
        let env = build_env(source).unwrap();
        assert_eq!(
            env.get_template("chat").unwrap().render(()).unwrap(),
            "{% generation %}{% generation %}{% endgeneration %}"
        );
        assert!(build_env("{% generation nope %}").is_err());
        let source =
            "{% raw %}{% unfinished '中文 {% endraw %}{% generation %}好{% endgeneration %}";
        let env = build_env(source).unwrap();
        assert_eq!(
            env.get_template("chat").unwrap().render(()).unwrap(),
            "{% unfinished '中文 好"
        );
    }

    #[test]
    fn qwen35_prompt_effort_is_model_scoped_and_preserves_defaults() {
        let original = vec![serde_json::json!({"role":"user", "content":"hello"})];
        let mut messages = original.clone();
        let mut options = ChatTemplateOptions::default();
        adapt_qwen35_reasoning_effort(Some("qwen35moe"), false, &mut messages, &mut options);
        assert_eq!(messages, original);

        let mut messages = original.clone();
        let mut options = ChatTemplateOptions {
            enable_thinking: Some(true),
            reasoning_effort: Some(ReasoningEffort::High),
            ..Default::default()
        };
        adapt_qwen35_reasoning_effort(Some("qwen35moe"), false, &mut messages, &mut options);
        assert_eq!(options.reasoning_effort, None);
        assert_eq!(messages.len(), 2);
        assert!(messages[0]["content"]
            .as_str()
            .unwrap()
            .contains("set to high"));

        let mut messages = original;
        let mut options = ChatTemplateOptions {
            enable_thinking: Some(true),
            reasoning_effort: Some(ReasoningEffort::High),
            ..Default::default()
        };
        adapt_qwen35_reasoning_effort(Some("llama"), false, &mut messages, &mut options);
        assert_eq!(options.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn qwen35_prompt_effort_merges_system_and_respects_no_think_or_native_support() {
        let system = serde_json::json!({"role":"system", "content":"Follow user policy."});
        let user = serde_json::json!({"role":"user", "content":"hello"});
        let mut messages = vec![system.clone(), user.clone()];
        let mut options = ChatTemplateOptions {
            enable_thinking: Some(true),
            reasoning_effort: Some(ReasoningEffort::Max),
            ..Default::default()
        };
        adapt_qwen35_reasoning_effort(Some("qwen35moe"), false, &mut messages, &mut options);
        assert_eq!(messages.len(), 2);
        assert!(messages[0]["content"]
            .as_str()
            .unwrap()
            .starts_with("Reasoning effort is set to max."));
        assert!(messages[0]["content"]
            .as_str()
            .unwrap()
            .ends_with("Follow user policy."));

        for (supports_effort, enabled) in [(false, false), (true, true)] {
            let mut messages = vec![system.clone(), user.clone()];
            let mut options = ChatTemplateOptions {
                enable_thinking: Some(enabled),
                reasoning_effort: Some(ReasoningEffort::Low),
                ..Default::default()
            };
            adapt_qwen35_reasoning_effort(
                Some("qwen35moe"),
                supports_effort,
                &mut messages,
                &mut options,
            );
            assert_eq!(messages, vec![system.clone(), user.clone()]);
            assert_eq!(
                options.reasoning_effort,
                supports_effort.then_some(ReasoningEffort::Low)
            );
        }
    }

    #[test]
    fn only_explicit_template_input_errors_are_classified_as_client_errors() {
        let render =
            |source| render_template(source, vec![], Value::Null, "", "", true, true).unwrap_err();
        assert!(
            TemplateError::Render(render("{{ raise_exception('bad input') }}")).is_invalid_input()
        );
        assert!(!TemplateError::Render(render("{% broken %}")).is_invalid_input());
        assert!(!TemplateError::Render(minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "a broken template operation",
        ))
        .is_invalid_input());
        assert!(!TemplateError::NoTemplate.is_invalid_input());
        assert!(TemplateError::Vision("marker mismatch".into()).is_invalid_input());
    }

    #[test]
    fn message_reasoning_is_separate_from_content_and_optional() {
        let mut message = ChatMessage {
            role: "assistant".into(),
            content: "Answer".into(),
            ..Default::default()
        };
        assert!(message_to_json(&message).get("reasoning_content").is_none());
        message.reasoning_content = Some("Earlier reasoning".into());
        let value = message_to_json(&message);
        assert_eq!(value["content"], "Answer");
        assert_eq!(value["reasoning_content"], "Earlier reasoning");
    }

    const TMPL: &str =
        "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}bos={{ bos_token }}";

    fn msgs() -> Vec<Value> {
        vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({"role": "assistant", "content": "yo"}),
        ]
    }

    #[test]
    fn cache_returns_identical_renders() {
        // Rendering the same template twice (second hits the compiled-env cache) is byte-identical.
        let a = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
        let b = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, "user:hi\nassistant:yo\nbos=<s>");
    }

    /// Every environment this crate hands out carries the [`CHAT_TEMPLATE_FUEL`] bound. Asserted on
    /// `build_env` directly (and instantly) so a future edit that reorders or drops the
    /// `set_fuel` call fails HERE, loudly, instead of only in the slow runaway test below.
    #[test]
    fn build_env_sets_the_fuel_bound() {
        let env = build_env(TMPL).expect("fixture template parses");
        assert_eq!(env.fuel(), Some(CHAT_TEMPLATE_FUEL));
    }

    /// A malicious template — one nested loop, 10^10 iterations — must FAIL rather than hang the
    /// process. This is the whole point of the fuel bound: the template ships inside a downloaded
    /// GGUF, and `serve` renders it inside a `spawn_blocking` that holds a `--parallel` slot.
    ///
    /// The loop is nested deliberately: minijinja caps a single `range()` at 100_000 elements, so
    /// the flat `{% for i in range(100000000) %}` form is rejected by minijinja itself and would
    /// prove nothing about fuel. Two nested 100_000 ranges are individually legal and multiply.
    ///
    /// Cost note: this test burns the REAL production budget (there is no smaller-fuel back door,
    /// on purpose — the test must exercise the environment `render_template` actually builds), so
    /// it runs for ~1s in release and ~5s in a debug `cargo test`. That is the price of proving the
    /// bound terminates; without it the same test never returns at all.
    #[test]
    fn runaway_template_runs_out_of_fuel_instead_of_hanging() {
        const RUNAWAY: &str =
            "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
        let err = render_template(RUNAWAY, msgs(), Value::Null, "<s>", "</s>", true, true)
            .expect_err("a 10^10-iteration template must be cut off, not rendered");
        assert_eq!(
            err.kind(),
            minijinja::ErrorKind::OutOfFuel,
            "must fail on the fuel bound, not incidentally: {err:#}"
        );
    }

    /// …and the bound does not clip legitimate work: an ordinary template renders byte-identically
    /// to what it produced before the limit existed. Pairs with the runaway test — a fuel limit
    /// that rejected real templates would "pass" that one for the wrong reason.
    #[test]
    fn fuel_bound_does_not_clip_a_normal_render() {
        let out = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
        assert_eq!(out, "user:hi\nassistant:yo\nbos=<s>");

        // A loop with real (but sane) trip count — 1000 iterations of string building — is far
        // under the budget too, so per-message work in a long conversation is never the thing that
        // trips the limit.
        const LOOPY: &str = "{% for i in range(1000) %}{{ i }},{% endfor %}";
        let out = render_template(LOOPY, msgs(), Value::Null, "", "", true, true)
            .expect("1000 iterations is legitimate work, not a runaway");
        assert!(out.starts_with("0,1,2,"), "{out}");
        assert!(out.ends_with(",999,"), "{out}");
    }

    #[test]
    fn cache_is_keyed_by_source() {
        // A distinct template source must not collide with a previously-cached one.
        let other = "ONLY:{{ messages[0].content }}";
        let a = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
        let b = render_template(other, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
        assert_ne!(a, b);
        assert_eq!(b, "ONLY:hi");
    }

    /// `sampling.no_think` drives the template's `enable_thinking`, read off a `Config` VALUE —
    /// never the environment (S7, R7). The truth table the env layer feeds this with:
    ///
    /// | `INFR_NO_THINK` | env layer emits | `sampling.no_think` | `enable_thinking` |
    /// | --------------- | --------------- | ------------------- | ----------------- |
    /// | unset           | `None`          | `false`             | `true`  (thinking) |
    /// | `"0"`           | `None`          | `false`             | `true`  (NO-OP)    |
    /// | `""`            | `Some(true)`    | `true`              | `false` (off)      |
    /// | `"1"`           | `Some(true)`    | `true`              | `false` (off)      |
    #[test]
    fn no_think_config_drives_enable_thinking() {
        let mut cfg = Config::default();
        assert!(
            ChatTemplateOptions::from_config(&cfg)
                .enable_thinking
                .unwrap(),
            "default = thinking ON"
        );
        cfg.sampling.no_think = true;
        assert!(
            !ChatTemplateOptions::from_config(&cfg)
                .enable_thinking
                .unwrap(),
            "sampling.no_think = thinking OFF"
        );

        // …and the flag really reaches the template context.
        const PROBE: &str = "think={{ enable_thinking }}";
        let mut cfg = Config::default();
        let on = render_template(
            PROBE,
            msgs(),
            Value::Null,
            "",
            "",
            true,
            ChatTemplateOptions::from_config(&cfg)
                .enable_thinking
                .unwrap(),
        )
        .unwrap();
        cfg.sampling.no_think = true;
        let off = render_template(
            PROBE,
            msgs(),
            Value::Null,
            "",
            "",
            true,
            ChatTemplateOptions::from_config(&cfg)
                .enable_thinking
                .unwrap(),
        )
        .unwrap();
        assert_eq!(on, "think=true");
        assert_eq!(off, "think=false");
    }
}
