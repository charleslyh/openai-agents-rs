//! Model settings (Python: `agents.model_settings.ModelSettings`).
//!
//! The frequently used subset of Python's 25 fields is supported. `tool_choice`,
//! `truncation` and `verbosity` are typed enums because Rust callers get no benefit from
//! untyped strings; every other setting maps one-to-one onto the provider request.

use opai_agents_macros::Setters;
use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// How the model is forced (or not) to call tools (Python: `ModelSettings.tool_choice`).
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    /// Let the model decide (`"auto"`).
    Auto,
    /// The model must call a tool (`"required"`).
    Required,
    /// The model must not call a tool (`"none"`).
    None,
    /// Force a specific function tool by name.
    Function(String),
    /// Provider-specific object, e.g. an MCP tool choice.
    Other(Value),
}

impl ToolChoice {
    /// Wire representation for the Chat Completions / Responses request body.
    pub fn to_request_value(&self) -> Value {
        match self {
            Self::Auto => Value::String("auto".into()),
            Self::Required => Value::String("required".into()),
            Self::None => Value::String("none".into()),
            Self::Function(name) => {
                serde_json::json!({"type": "function", "function": {"name": name}})
            }
            Self::Other(v) => v.clone(),
        }
    }
}

impl From<&str> for ToolChoice {
    fn from(value: &str) -> Self {
        match value {
            "auto" => Self::Auto,
            "required" => Self::Required,
            "none" => Self::None,
            other => Self::Function(other.to_string()),
        }
    }
}

impl From<String> for ToolChoice {
    fn from(value: String) -> Self {
        value.as_str().into()
    }
}

impl Serialize for ToolChoice {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_request_value().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(match value {
            Value::String(s) => s.as_str().into(),
            Value::Object(map) => match map.get("function").and_then(|f| f.get("name")) {
                Some(Value::String(name)) => Self::Function(name.clone()),
                _ => Self::Other(Value::Object(map)),
            },
            other => Self::Other(other),
        })
    }
}

/// Context truncation strategy (Python: `ModelSettings.truncation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// Let the provider truncate when needed.
    Auto,
    /// Never truncate; error instead.
    Disabled,
}

/// Verbosity constraint (Python: `ModelSettings.verbosity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verbosity {
    /// Terse answers.
    Low,
    /// Default verbosity.
    Medium,
    /// Detailed answers.
    High,
}

/// Generates a string-backed enum whose unknown values round-trip through `Other`, so a level a
/// provider adds later still reaches the wire without an SDK release.
macro_rules! open_string_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $($(#[$vmeta:meta])* $variant:ident => $wire:literal,)* }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum $name {
            $($(#[$vmeta])* $variant,)*
            /// A value this SDK version does not know, sent as is.
            Other(String),
        }

        impl $name {
            /// The wire string.
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $wire,)*
                    Self::Other(s) => s,
                }
            }

            /// Parse a known wire string; `None` for anything else.
            pub fn known(value: &str) -> Option<Self> {
                match value {
                    $($wire => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::known(value).unwrap_or_else(|| Self::Other(value.to_string()))
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = String::deserialize(deserializer)?;
                Ok(Self::from(value.as_str()))
            }
        }
    };
}

open_string_enum! {
    /// How hard a reasoning model thinks (OpenAI `reasoning.effort`; Chat Completions
    /// `reasoning_effort`).
    ReasoningEffort {
        /// No reasoning (`"none"`).
        None => "none",
        /// `"minimal"`.
        Minimal => "minimal",
        /// `"low"`.
        Low => "low",
        /// `"medium"`.
        Medium => "medium",
        /// `"high"`.
        High => "high",
        /// `"xhigh"`.
        XHigh => "xhigh",
    }
}

open_string_enum! {
    /// Whether and how the provider returns a summary of the reasoning (`reasoning.summary`).
    ReasoningSummary {
        /// Let the provider choose (`"auto"`).
        Auto => "auto",
        /// `"concise"`.
        Concise => "concise",
        /// `"detailed"`.
        Detailed => "detailed",
    }
}

impl ReasoningEffort {
    /// Split a trailing `:<effort>` off a model name: `"o4-mini:high"` gives
    /// `("o4-mini", Some(High))` (Rust-only, `docs/DEVIATIONS.md` X-006).
    ///
    /// Only the known levels are recognized, so provider tags such as Ollama's `llama3:8b` or
    /// OpenRouter's `:free` are left alone. A name with no recognized suffix is returned as is.
    pub fn split_model_name(name: &str) -> (&str, Option<Self>) {
        match name.rsplit_once(':') {
            Some((base, suffix)) if !base.is_empty() => match Self::known(suffix) {
                Some(effort) => (base, Some(effort)),
                None => (name, None),
            },
            _ => (name, None),
        }
    }
}

/// Reasoning configuration (Python: `openai.types.shared.Reasoning`).
///
/// Responses sends it as the request's `reasoning` object; Chat Completions only has
/// `reasoning_effort`, so the adapter sends [`Reasoning::effort`] there and ignores the rest
/// (with a warning), like Python. Fields this SDK does not model (`mode`, `context`, ...) go in
/// [`Reasoning::extra`] and are sent to the Responses API unchanged.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Reasoning {
    /// How hard the model thinks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// Whether to return a summary of the reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummary>,
    /// Other `reasoning` fields, sent as is (Responses only).
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Reasoning {
    /// Reasoning with the given effort.
    pub fn effort(effort: impl Into<ReasoningEffort>) -> Self {
        Self {
            effort: Some(effort.into()),
            ..Self::default()
        }
    }

    /// Also ask for a reasoning summary.
    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<ReasoningSummary>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    /// Set an untyped `reasoning` field (Responses only).
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// The Responses API `reasoning` object.
    pub fn to_request_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| Value::Object(Map::new()))
    }
}

/// Overlay two `reasoning` values field by field: choosing a lower `effort` for one run keeps the
/// `summary` the deployment configured, and vice versa.
///
/// Deliberately a free function here rather than a method on [`Reasoning`]: `Reasoning` is a
/// provider wire payload (`openai.types.shared.Reasoning`), not one of this crate's configuration
/// layers. How two of them combine is a rule of the layer that holds them ([`ModelSettings`]);
/// putting it on the atom would teach a request DTO about this SDK's layering.
///
/// The destructuring pattern names every field and has no `..`, so adding a field to `Reasoning`
/// stops this function compiling — the "you cannot forget the new field" guarantee comes from the
/// pattern, not from where the function lives.
fn merge_reasoning(base: &Reasoning, over: &Reasoning) -> Reasoning {
    let Reasoning {
        effort,
        summary,
        extra,
    } = over;
    Reasoning {
        effort: effort.clone().or_else(|| base.effort.clone()),
        summary: summary.clone().or(base.summary.clone()),
        extra: merge_maps(Some(&base.extra), Some(extra)).unwrap_or_default(),
    }
}

impl From<ReasoningEffort> for Reasoning {
    fn from(effort: ReasoningEffort) -> Self {
        Self::effort(effort)
    }
}

impl TryFrom<Value> for Reasoning {
    type Error = serde_json::Error;

    /// Accept the old untyped form, e.g. `json!({"effort": "high", "summary": "auto"})`.
    fn try_from(value: Value) -> Result<Self, Self::Error> {
        serde_json::from_value(value)
    }
}

/// Tunable parameters forwarded to the model provider.
///
/// Build one by chaining: `ModelSettings::new().temperature(0.2).max_tokens(64)`. Every field is
/// public, so `settings.temperature = None` also works; the setters exist so a whole settings
/// value stays one expression when it is passed to `RunOptions::model_settings`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Setters)]
#[setters(all)]
pub struct ModelSettings {
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling.
    pub top_p: Option<f32>,
    /// Penalizes tokens by frequency.
    pub frequency_penalty: Option<f32>,
    /// Penalizes tokens by presence.
    pub presence_penalty: Option<f32>,
    /// Tool choice hint.
    pub tool_choice: Option<ToolChoice>,
    /// Whether the model may emit several tool calls in one turn.
    pub parallel_tool_calls: Option<bool>,
    /// Context truncation strategy.
    pub truncation: Option<Truncation>,
    /// Maximum output tokens.
    pub max_tokens: Option<u32>,
    /// Reasoning configuration. A `:<effort>` suffix on a model name (`"o4-mini:high"`) fills
    /// in [`Reasoning::effort`] when this does not set one.
    pub reasoning: Option<Reasoning>,
    /// Verbosity constraint.
    pub verbosity: Option<Verbosity>,
    /// Metadata attached to the request. Replaced (not merged) by `resolve()`.
    pub metadata: Option<Map<String, Value>>,
    /// Whether the provider should store the response.
    pub store: Option<bool>,
    /// Number of top logprobs to return.
    pub top_logprobs: Option<u32>,
    /// Ask streaming Chat Completions to include a usage chunk.
    pub include_usage: Option<bool>,
    /// Extra output fields to include (Responses API `include`).
    pub response_include: Option<Vec<String>>,
    /// Extra JSON fields merged into the provider request.
    ///
    /// Python hands this to the OpenAI SDK as the nested `extra_body` argument, which the SDK
    /// merges over the request body, so it has the **highest precedence**: it overrides both the
    /// mapped settings and [`Self::extra_args`].
    pub extra_body: Option<Value>,
    /// Extra HTTP headers for the provider request.
    pub extra_headers: Option<Map<String, Value>>,
    /// Extra URL query parameters for the provider request (Python: `extra_query`), for gateways
    /// that select an API version or a deployment through the query string. String, number and
    /// boolean values are sent as text; arrays repeat the key; `null` values are skipped.
    pub extra_query: Option<Map<String, Value>>,
    /// Keep the provider's raw `usage` object on `ModelResponse.raw_usage`
    /// (Python: `preserve_raw_usage`). It does not ask the provider for usage; see
    /// [`Self::include_usage`] for streaming.
    pub preserve_raw_usage: Option<bool>,
    /// Arbitrary keyword arguments forwarded to the provider.
    ///
    /// Python merges these into the API call kwargs and raises `TypeError` when a key is already
    /// set, so here a key that collides with a mapped setting or a request field (e.g. `model`)
    /// is an error instead of being silently dropped. Only unmapped keys are filled in, and
    /// [`Self::extra_body`] still wins over them. Unlike every other mapping, `resolve()` merges
    /// these dictionaries instead of replacing them.
    pub extra_args: Option<Map<String, Value>>,
    /// Per-attempt timeout in seconds.
    pub timeout: Option<f32>,
    /// Opt-in runner-managed retries for model calls (Python: `ModelSettings.retry`).
    pub retry: Option<crate::retry::ModelRetrySettings>,
}

/// Overlay the non-`None` fields of `over` on top of `base`.
///
/// Every field is replaced when the overlay sets it, **except** `extra_args`, whose dictionaries
/// are merged (Python merges only that one; `model_settings.py:273-282`). `tool_choice` may
/// additionally be cleared back to `None` by the reset logic in the runner.
///
/// `over` is optional because a layer that sets nothing is a real case: `None` leaves `base`
/// as it is, so a caller can pass `b.settings` without asking whether it exists.
///
/// A free function rather than a method, and the same shape as [`merge_reasoning`] and
/// [`merge_retry`]: combining two settings values is a rule of whoever holds both, not a
/// capability of the value being combined.
pub fn merge(base: &ModelSettings, over: Option<&ModelSettings>) -> ModelSettings {
    let Some(over) = over else {
        return base.clone();
    };
    let mut out = base.clone();
    macro_rules! overlay {
        ($($field:ident),* $(,)?) => {
            $(if over.$field.is_some() {
                out.$field = over.$field.clone();
            })*
        };
    }
    overlay!(
        temperature,
        top_p,
        frequency_penalty,
        presence_penalty,
        tool_choice,
        parallel_tool_calls,
        truncation,
        max_tokens,
        verbosity,
        store,
        top_logprobs,
        include_usage,
        response_include,
        metadata,
        extra_body,
        extra_headers,
        extra_query,
        preserve_raw_usage,
        timeout,
    );
    // Compound settings values overlay field by field, unlike the scalars above.
    out.reasoning = merge_field(&base.reasoning, &over.reasoning, merge_reasoning);
    out.retry = merge_field(&base.retry, &over.retry, merge_retry);
    // Python merges only `extra_args`; every other mapping is replaced wholesale.
    out.extra_args = merge_maps(base.extra_args.as_ref(), over.extra_args.as_ref());
    out
}

/// Apply `combine` when both sides are present, keeping whichever side exists otherwise.
fn merge_field<T, F>(base: &Option<T>, over: &Option<T>, combine: F) -> Option<T>
where
    F: Fn(&T, &T) -> T,
    T: Clone,
{
    match (base, over) {
        (Some(base), None) => Some(base.clone()),
        (None, None) => None,
        (None, Some(over)) => Some(over.clone()),
        (Some(base), Some(over)) => Some(combine(base, over)),
    }
}

/// Overlay two `retry` values: non-`None` fields win, and the backoff is merged field by field
/// (Python: `_merge_retry_settings`).
fn merge_retry(
    base: &crate::retry::ModelRetrySettings,
    over: &crate::retry::ModelRetrySettings,
) -> crate::retry::ModelRetrySettings {
    crate::retry::ModelRetrySettings {
        max_retries: over.max_retries.or(base.max_retries),
        backoff: merge_field(&base.backoff, &over.backoff, merge_retry_backoff),
        policy: over.policy.clone().or_else(|| base.policy.clone()),
    }
}

/// Overlay the non-`None` fields of `over` (Python: `_merge_backoff_settings`).
fn merge_retry_backoff(
    base: &crate::retry::ModelRetryBackoffSettings,
    over: &crate::retry::ModelRetryBackoffSettings,
) -> crate::retry::ModelRetryBackoffSettings {
    crate::retry::ModelRetryBackoffSettings {
        initial_delay: over.initial_delay.or(base.initial_delay),
        max_delay: over.max_delay.or(base.max_delay),
        multiplier: over.multiplier.or(base.multiplier),
        jitter: over.jitter.or(base.jitter),
    }
}

fn merge_maps(
    base: Option<&Map<String, Value>>,
    overlay: Option<&Map<String, Value>>,
) -> Option<Map<String, Value>> {
    match (base, overlay) {
        (None, None) => None,
        (Some(b), None) => Some(b.clone()),
        (None, Some(o)) => Some(o.clone()),
        (Some(b), Some(o)) => {
            let mut merged = b.clone();
            for (k, v) in o {
                merged.insert(k.clone(), v.clone());
            }
            Some(merged)
        }
    }
}

/// Default model settings used when an agent does not override them.
pub fn get_default_model_settings() -> ModelSettings {
    ModelSettings::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    // `#[setters(all)]`: every field gets a setter, `#[setter(skip)]` opts out, and
    // `#[setter(name = "..")]` renames one. The struct exists only to pin the macro's two modes;
    // compilation itself is most of the assertion.
    #[derive(Setters)]
    #[setters(all)]
    struct AllMode {
        /// A plain field.
        pub plain: Option<u8>,
        /// An owned value, not an Option.
        pub required: u8,
        /// Renamed setter.
        #[setter(name = "renamed_setter")]
        pub original: Option<u8>,
        /// Skipped: no setter is generated for this field.
        #[setter(skip)]
        pub skipped: u8,
    }

    // `#[setters(only)]` (the default): a field needs `#[setter]` to get one.
    #[derive(Setters)]
    #[setters(only)]
    struct OnlyMode {
        /// Has a setter.
        #[setter]
        pub included: Option<u8>,
        /// No attribute, so no setter.
        pub excluded: u8,
    }

    #[test]
    fn all_mode_generates_a_setter_for_every_field() {
        let v = AllMode {
            plain: None,
            required: 0,
            original: None,
            skipped: 0,
        };
        // `plain` had no attribute at all: in `all` mode that is still a setter.
        let v = v.plain(7).required(3);
        assert_eq!(v.plain, Some(7));
        assert_eq!(v.required, 3);
        // `None` still clears, so the mode does not change the parameter shape.
        assert_eq!(v.plain(None).plain, None);
    }

    #[test]
    fn all_mode_honours_skip_and_name() {
        let v = AllMode {
            plain: None,
            required: 0,
            original: None,
            skipped: 0,
        };
        // Renamed setter works under its new name, still writing the original field.
        let v = v.renamed_setter(5);
        assert_eq!(v.original, Some(5));
        // `skipped` keeps its value untouched by every setter in the chain.
        assert_eq!(v.plain(1).skipped, 0);
    }

    #[test]
    fn only_mode_generates_setters_only_for_annotated_fields() {
        let v = OnlyMode {
            included: None,
            excluded: 0,
        };
        let v = v.included(9);
        assert_eq!(v.included, Some(9));
        // `excluded` has no setter; reading it proves it is still a normal public field.
        assert_eq!(v.excluded, 0);
    }

    /// The three shapes a `#[setter]` on an `Option<T>` field must accept: a bare value, an
    /// explicit `Some`, and `None` to clear. `Option<T>: From<T>` supplies the first; `None`
    /// infers its type from the `impl Into<Option<T>>` bound.
    #[test]
    fn setters_accept_a_bare_value_some_and_none() {
        let s = ModelSettings::default().temperature(0.2).max_tokens(64);
        assert_eq!(s.temperature, Some(0.2));
        assert_eq!(s.max_tokens, Some(64));

        let s = ModelSettings::default()
            .temperature(Some(0.2))
            .max_tokens(Some(64));
        assert_eq!(s.temperature, Some(0.2));
        assert_eq!(s.max_tokens, Some(64));

        // `None` clears the field: the setter would be useless for `merge` semantics otherwise.
        let s = ModelSettings::default().temperature(0.2).temperature(None);
        assert_eq!(s.temperature, None);
    }

    /// Chaining one setter per field is the point: a whole settings value stays one expression.
    #[test]
    fn setters_chain_without_naming_the_struct_again() {
        let s = ModelSettings::default()
            .temperature(0.1)
            .top_p(0.9)
            .max_tokens(128)
            .store(true)
            .include_usage(true);
        assert_eq!(s.temperature, Some(0.1));
        assert_eq!(s.top_p, Some(0.9));
        assert_eq!(s.max_tokens, Some(128));
        assert_eq!(s.store, Some(true));
        assert_eq!(s.include_usage, Some(true));
    }

    /// `Option<String>` fields cannot take a `&str`: `Option<String>: From<&str>` does not exist.
    /// The `&str` form is a documented limitation rather than a bug, so it is pinned here.
    #[test]
    fn string_fields_take_an_owned_value() {
        let mut metadata = Map::new();
        metadata.insert("team".into(), Value::from("payments"));
        let s = ModelSettings::default().metadata(metadata.clone());
        assert_eq!(s.metadata, Some(metadata));
    }

    fn map(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    }

    /// A run that only turns the effort down keeps the summary the deployment configured: the two
    /// are independent sub-fields of one compound value, not one indivisible value.
    #[test]
    fn resolve_overlays_reasoning_field_by_field() {
        let base = ModelSettings {
            reasoning: Some(
                Reasoning::effort(ReasoningEffort::High).with_summary(ReasoningSummary::Detailed),
            ),
            ..Default::default()
        };
        let overlay = ModelSettings {
            reasoning: Some(Reasoning::effort(ReasoningEffort::Low)),
            ..Default::default()
        };
        let merged = merge(&base, Some(&overlay));
        let reasoning = merged.reasoning.expect("reasoning kept");
        assert_eq!(reasoning.effort, Some(ReasoningEffort::Low));
        assert_eq!(
            reasoning.summary,
            Some(ReasoningSummary::Detailed),
            "a lower effort must not drop the configured summary"
        );
    }

    /// An absent override leaves the base untouched, so a caller can pass a settings field it
    /// never set without asking first.
    #[test]
    fn merge_leaves_the_base_when_there_is_no_override() {
        let base = ModelSettings {
            temperature: Some(0.3),
            max_tokens: Some(11),
            ..Default::default()
        };
        assert_eq!(merge(&base, None), base);
    }

    /// The reverse direction too: setting only the summary keeps the base effort.
    #[test]
    fn resolve_keeps_the_base_effort_when_only_the_summary_is_overridden() {
        let base = ModelSettings {
            reasoning: Some(
                Reasoning::effort(ReasoningEffort::High).with_summary(ReasoningSummary::Auto),
            ),
            ..Default::default()
        };
        let overlay = ModelSettings {
            reasoning: Some(Reasoning::default().with_summary(ReasoningSummary::Concise)),
            ..Default::default()
        };
        let reasoning = merge(&base, Some(&overlay))
            .reasoning
            .expect("reasoning kept");
        assert_eq!(reasoning.effort, Some(ReasoningEffort::High));
        assert_eq!(reasoning.summary, Some(ReasoningSummary::Concise));
    }

    #[test]
    fn resolve_merges_reasoning_extra() {
        let base = ModelSettings {
            reasoning: Some(Reasoning::effort(ReasoningEffort::High).with_extra("mode", 1.into())),
            ..Default::default()
        };
        let overlay = ModelSettings {
            reasoning: Some(Reasoning::default().with_extra("context", 2.into())),
            ..Default::default()
        };
        let reasoning = merge(&base, Some(&overlay))
            .reasoning
            .expect("reasoning kept");
        assert_eq!(reasoning.effort, Some(ReasoningEffort::High));
        assert_eq!(reasoning.extra.get("mode"), Some(&Value::from(1)));
        assert_eq!(reasoning.extra.get("context"), Some(&Value::from(2)));
    }

    #[test]
    fn resolve_merges_retry_field_by_field() {
        use crate::retry::ModelRetryBackoffSettings;

        let base = ModelSettings {
            retry: Some(
                crate::retry::ModelRetrySettings::new(
                    3,
                    crate::retry::RetryPolicy::new(|_| async { crate::retry::RetryDecision::no() }),
                )
                .with_backoff(ModelRetryBackoffSettings {
                    multiplier: Some(2.0),
                    ..Default::default()
                }),
            ),
            ..Default::default()
        };
        let overlay = ModelSettings {
            retry: Some(crate::retry::ModelRetrySettings::default().with_backoff(
                ModelRetryBackoffSettings {
                    jitter: Some(false),
                    ..Default::default()
                },
            )),
            ..Default::default()
        };
        let retry = merge(&base, Some(&overlay)).retry.expect("retry kept");
        assert_eq!(
            retry.max_retries,
            Some(3),
            "unset in the overlay: base wins"
        );
        let backoff = retry.backoff.expect("backoff kept");
        assert_eq!(backoff.multiplier, Some(2.0), "base sub-field kept");
        assert_eq!(backoff.jitter, Some(false), "overlay sub-field wins");
    }

    #[test]
    fn resolve_overlays_non_none_values() {
        let base = ModelSettings {
            temperature: Some(0.1),
            max_tokens: Some(10),
            ..Default::default()
        };
        let overlay = ModelSettings {
            temperature: Some(0.9),
            ..Default::default()
        };
        let merged = merge(&base, Some(&overlay));
        assert_eq!(merged.temperature, Some(0.9));
        assert_eq!(merged.max_tokens, Some(10));
    }

    #[test]
    fn resolve_merges_dictionaries() {
        let base = ModelSettings {
            extra_args: Some(map(&[("a", Value::from(1))])),
            extra_headers: Some(map(&[("x", Value::from("1"))])),
            ..Default::default()
        };
        let overlay = ModelSettings {
            extra_args: Some(map(&[("b", Value::from(2))])),
            ..Default::default()
        };
        let merged = merge(&base, Some(&overlay));
        assert_eq!(merged.extra_args.as_ref().unwrap().len(), 2);
        assert_eq!(merged.extra_headers.as_ref().unwrap().len(), 1);
    }

    /// Python merges only `extra_args` (`model_settings.py:273`); every other mapping is
    /// replaced by a non-`None` override.
    #[test]
    fn resolve_replaces_every_mapping_but_extra_args() {
        let base = ModelSettings {
            metadata: Some(map(&[("tenant", Value::from("acme"))])),
            extra_body: Some(serde_json::json!({"seed": 1})),
            extra_headers: Some(map(&[("x", Value::from("1"))])),
            extra_args: Some(map(&[("a", Value::from(1))])),
            ..Default::default()
        };
        let overlay = ModelSettings {
            metadata: Some(map(&[("team", Value::from("core"))])),
            extra_body: Some(serde_json::json!({"seed": 2})),
            extra_headers: Some(map(&[("y", Value::from("2"))])),
            extra_args: Some(map(&[("b", Value::from(2))])),
            ..Default::default()
        };
        let merged = merge(&base, Some(&overlay));
        assert_eq!(merged.metadata.as_ref().unwrap().len(), 1);
        assert!(merged.metadata.as_ref().unwrap().contains_key("team"));
        assert_eq!(merged.extra_body, Some(serde_json::json!({"seed": 2})));
        assert_eq!(merged.extra_headers.as_ref().unwrap().len(), 1);
        assert_eq!(merged.extra_args.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn reasoning_round_trips_and_keeps_unknown_fields() {
        let reasoning = Reasoning::effort(ReasoningEffort::High)
            .with_summary(ReasoningSummary::Auto)
            .with_extra("mode", Value::from("deep"));
        let value = reasoning.to_request_value();
        assert_eq!(
            value,
            serde_json::json!({"effort": "high", "summary": "auto", "mode": "deep"})
        );
        let back = Reasoning::try_from(value).expect("parse");
        assert_eq!(back, reasoning);
        let future = Reasoning::try_from(serde_json::json!({"effort": "ultra"})).expect("parse");
        assert_eq!(future.effort, Some(ReasoningEffort::Other("ultra".into())));
        assert_eq!(
            Reasoning::default().to_request_value(),
            serde_json::json!({})
        );
    }

    #[test]
    fn model_name_suffix_names_a_known_effort_only() {
        assert_eq!(
            ReasoningEffort::split_model_name("o4-mini:high"),
            ("o4-mini", Some(ReasoningEffort::High))
        );
        assert_eq!(
            ReasoningEffort::split_model_name("openai/gpt-5:minimal"),
            ("openai/gpt-5", Some(ReasoningEffort::Minimal))
        );
        for untouched in [
            "llama3:8b",
            "deepseek/r1:free",
            "gpt-4o",
            ":high",
            "a:b:latest",
        ] {
            assert_eq!(
                ReasoningEffort::split_model_name(untouched),
                (untouched, None),
                "{untouched}"
            );
        }
    }

    #[test]
    fn tool_choice_round_trips_through_json() {
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::None,
            ToolChoice::Function("lookup".into()),
            ToolChoice::Other(serde_json::json!({"type": "mcp"})),
        ] {
            let value = serde_json::to_value(&choice).expect("serialize");
            let back: ToolChoice = serde_json::from_value(value).expect("deserialize");
            assert_eq!(back, choice);
        }
        assert_eq!(
            ToolChoice::Function("x".into()).to_request_value(),
            serde_json::json!({"type": "function", "function": {"name": "x"}})
        );
        assert_eq!(ToolChoice::from("none"), ToolChoice::None);
        assert_eq!(
            ToolChoice::from("other"),
            ToolChoice::Function("other".into())
        );
    }
}
