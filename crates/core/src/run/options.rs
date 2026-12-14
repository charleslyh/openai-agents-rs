//! `RunOptions`, per-call options for a run, the topic groups hanging off it and the leaf types
//! those groups use (Python: `Runner.run`'s keyword arguments, including `run_config=`).
//!
//! One file, not two, and it is named for what dominates it. `RunOptions` used to sit in
//! `config.rs` while its own groups (`TracingOptions`, `HandoffOptions`, `ToolOptions`) sat in
//! `options.rs` — the two names pointed at each other's contents, and every reader had to check
//! which file a given type was in. After merging them, `config.rs` was the wrong survivor: four of
//! this file's types are `*Options` and the rest are their leaf types, so `options.rs` is the
//! accurate name (`docs/DEVIATIONS.md`, X-041).
//!
//! Model selection, model settings, the per-call input filter, the session input callback and the
//! session read settings are fields of `RunOptions`, not groups: none of them shares a group with
//! another field that only makes sense alongside it. `ModelPipeline` and `SessionReadPolicy` were
//! tried as groups for the first and third of these and removed (`X-038`, `X-040`): neither had a
//! function that ever read the group as a whole, their edit closures (`.model_opts(..)`,
//! `.session_policy(..)`) had zero real callers, and a whole-group assignment could silently drop
//! a field set earlier in the same chain. The remaining groups (`tracing`, `handoff`, `tools`) are
//! genuine topic clusters: a caller reaches for `options.tracing.workflow_name` instead of
//! scanning twenty-odd sibling fields. Each group has a chain method on `RunOptions` that replaces
//! the whole group (`.tracing(TracingOptions { .. })`, `.handoff(..)`, `.tools(..)`), or assign
//! fields directly (`options.tracing.workflow_name = Some(..)`).

use std::future::Future;
use std::sync::Arc;

use opai_agents_macros::Setters;
use tokio_util::sync::CancellationToken;

use serde_json::Value;

use crate::agent::Agent;
use crate::extensions::Extensions;
use crate::guardrail::{InputGuardrail, OutputGuardrail};
use crate::lifecycle::RunHooks;
use crate::memory::{Session, SessionInputCallback, SessionSettings};
use crate::model::provider::ModelProvider;
use crate::model::{CallModelInputFilter, ModelRef};
use crate::model_settings::ModelSettings;
use crate::run_context::RunContextWrapper;
use crate::runtime::Runtime;

use super::errors::RunErrorHandlers;
use crate::handoffs::{HandoffHistoryMapper, HandoffInputFilter};

/// Default max turns (Python: `DEFAULT_MAX_TURNS = 10`).
pub const DEFAULT_MAX_TURNS: usize = 10;

/// Default for `trace_include_sensitive_data`, mirroring Python's
/// `OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA` (defaults to true).
pub fn default_trace_include_sensitive_data() -> bool {
    match std::env::var("OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA") {
        Ok(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    }
}

/// Default text that replaces a tool output withheld by an output guardrail
/// (Python: `OUTPUT_GUARDRAIL_BLOCKED_TOOL_OUTPUT`).
pub const OUTPUT_GUARDRAIL_BLOCKED_TOOL_OUTPUT: &str = "Output withheld by an output guardrail.";

/// Data passed to an output guardrail blocked-message formatter
/// (Python: `OutputGuardrailBlockedMessageArgs`).
#[derive(Debug, Clone)]
pub struct OutputGuardrailBlockedMessageArgs {
    /// The SDK default placeholder.
    pub default_message: String,
    /// Name of the output guardrail that tripped.
    pub guardrail_name: String,
    /// The agent whose final output was rejected.
    pub agent: Arc<Agent>,
    /// The run context.
    pub run_context: RunContextWrapper,
}

/// Placeholder for a tool output rejected by an output guardrail
/// (Python: `RunConfig.output_guardrail_blocked_message`).
#[derive(Clone)]
pub enum OutputGuardrailBlockedMessage {
    /// A fixed, non-empty message.
    Text(String),
    /// A synchronous formatter; `None`, an empty string or a panic falls back to the default.
    Formatter(Arc<dyn Fn(OutputGuardrailBlockedMessageArgs) -> Option<String> + Send + Sync>),
}

impl std::fmt::Debug for OutputGuardrailBlockedMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(text) => f.debug_tuple("Text").field(text).finish(),
            Self::Formatter(_) => f.write_str("Formatter(..)"),
        }
    }
}

impl OutputGuardrailBlockedMessage {
    /// Build a formatter variant from a closure.
    pub fn formatter<F>(f: F) -> Self
    where
        F: Fn(OutputGuardrailBlockedMessageArgs) -> Option<String> + Send + Sync + 'static,
    {
        Self::Formatter(Arc::new(f))
    }
}

/// Resolve the placeholder for a tripped tool-output guardrail
/// (Python: `_resolve_output_guardrail_blocked_message`). Never fails: any problem with the
/// configured message yields the default.
pub(crate) fn resolve_blocked_message(
    options: &RunOptions,
    guardrail_name: &str,
    agent: &Arc<Agent>,
    context: &RunContextWrapper,
) -> String {
    let default = OUTPUT_GUARDRAIL_BLOCKED_TOOL_OUTPUT.to_string();
    let resolved = match &options.tool_options.guardrail_blocked_message {
        None => return default,
        Some(OutputGuardrailBlockedMessage::Text(text)) => Some(text.clone()),
        Some(OutputGuardrailBlockedMessage::Formatter(format)) => {
            let args = OutputGuardrailBlockedMessageArgs {
                default_message: default.clone(),
                guardrail_name: guardrail_name.to_string(),
                agent: Arc::clone(agent),
                run_context: context.clone(),
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| format(args)))
                .ok()
                .flatten()
        }
    };
    resolved.filter(|text| !text.is_empty()).unwrap_or(default)
}

/// What to do when a function tool and a handoff (or two tools) share a name
/// (Python: `RunConfig.tool_name_collision_policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolNameCollisionPolicy {
    /// Log a warning and expose only the winner of each collision (default).
    #[default]
    Warn,
    /// Fail with a `UserError` before the model is called.
    Error,
}

/// Which tool error a [`ToolErrorFormatter`] is formatting (Python: `ToolErrorFormatterArgs.kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolErrorKind {
    /// A human rejected the tool call without giving a message.
    ApprovalRejected,
    /// The model called a tool the agent does not have
    /// (only with [`ToolNotFoundBehavior::ReturnErrorToModel`]).
    ToolNotFound,
}

/// Data passed to [`ToolOptions::error_formatter`](super::ToolOptions::error_formatter) (Python: `ToolErrorFormatterArgs`).
///
/// Python also passes `tool_type`; every Rust tool is a function tool, so it is omitted.
#[derive(Debug, Clone)]
pub struct ToolErrorFormatterArgs {
    /// The category of tool error being formatted.
    pub kind: ToolErrorKind,
    /// Name of the tool the model called.
    pub tool_name: String,
    /// The tool call id.
    pub call_id: String,
    /// The SDK default message for this error kind.
    pub default_message: String,
    /// The active run context.
    pub run_context: RunContextWrapper,
}

/// Rewrites the model-visible text of a tool error; `None` keeps the default
/// (Python: `ToolErrorFormatter`).
pub type ToolErrorFormatter = Arc<
    dyn Fn(
            ToolErrorFormatterArgs,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send>>
        + Send
        + Sync,
>;

/// What to do when the model calls a tool the agent does not have
/// (Python: `RunConfig.tool_not_found_behavior`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolNotFoundBehavior {
    /// Fail the run with a model behavior error (Python: `"raise_error"`, default).
    #[default]
    RaiseError,
    /// Send an error output back to the model so it can recover
    /// (Python: `"return_error_to_model"`).
    ReturnErrorToModel,
}

/// Per-call options for [`crate::run::Runner::run`] / [`crate::run::Runner::run_streamed`]
/// (Python: `Runner.run`'s keyword arguments, including `run_config=`).
///
/// Every field is public, so field assignment on a mutable value works for all of them:
///
/// ```ignore
/// let mut options = RunOptions::new();
/// options.max_turns = Some(5);
/// options.session = Some(session);
/// ```
///
/// The chain methods exist for the cases where assignment is not equivalent or is clearly worse:
/// [`RunOptions::insert_context`] inserts into a map,
/// [`RunOptions::input_guardrail`]/[`RunOptions::output_guardrail`] append to a list,
/// [`RunOptions::model_input_filter`] takes an already-built `CallModelInputFilter` (build one
/// with [`crate::context::input_filter`] or [`crate::reducer_filter`]),
/// `.tracing(TracingOptions { .. })`/`.handoff(..)`/`.tools(..)` replace a whole group in one
/// expression, and the rest keep a `RunOptions` as a single expression rather than a `let mut`
/// plus assignments.
///
/// `insert_context` is the one verb-first name: it inserts into the [`RunOptions::extensions`]
/// map rather than writing a field.
///
/// The topic groups (`tracing`, `handoff`, `tools`) are plain structs with all-public fields;
/// replace a whole group with its chain method (`.tracing(TracingOptions { .. })`, `.handoff(..)`,
/// `.tools(..)`) or assign fields directly (`options.tracing.workflow_name = Some(..)`). Model
/// selection, model settings, the per-call input filter, the session input callback and the
/// session read settings are not grouped: they are independent fields on `RunOptions` (`model_ref`,
/// `model_provider`, `model_settings`, `model_input_filter`, `session_input_callback`,
/// `session_settings`), so setting one never risks silently clearing another
/// (`docs/DEVIATIONS.md`). `RunOptions` is
/// itself `#[non_exhaustive]`, so a struct literal does not compile outside this crate; start from
/// [`RunOptions::default`] and assign fields or chain (field mutation on an existing value is
/// always allowed, `#[non_exhaustive]` only blocks literal construction).
///
/// [`RunOptions::default()`] supplies the default turn limit and workflow name.
#[derive(Clone, Setters)]
#[non_exhaustive]
pub struct RunOptions {
    /// Max turns before [`crate::error::MaxTurnsExceeded`].
    #[setter]
    pub max_turns: Option<usize>,
    /// Override model for the whole run: an instance, or a name resolved by
    /// [`RunOptions::model_provider`] (Python: `RunConfig.model`).
    ///
    /// `#[setter(into)]`: the setter is named `model` (the field name would expose the internal
    /// `_ref` suffix), and takes anything [`ModelRef`] converts from -- `&str`, `String`, or an
    /// `Arc<dyn Model>`. [`ModelRef`] has `From<&str>`/`From<String>`/`From<Arc<dyn Model>>`, so
    /// the default `Into<Option<ModelRef>>` form would reject `.model("gpt-4o")`.
    #[setter(into, name = "model")]
    pub model_ref: Option<ModelRef>,
    /// Provider used to resolve string model names (Python: `RunConfig.model_provider`).
    ///
    /// When unset, names go through the default set with
    /// [`crate::set_default_model_provider_factory`].
    ///
    /// `#[setter(exact)]`: the setter takes `Option<Arc<dyn ModelProvider>>` exactly as written.
    /// A generic `impl Into<..>` parameter would stop `Arc<ConcreteProvider>` from unsizing to the
    /// trait object, so every call site would need an explicit `as` cast.
    #[setter(exact)]
    pub model_provider: Option<Arc<dyn ModelProvider>>,
    /// Settings merged over the agent's own (Python: `RunConfig.model_settings`).
    #[setter]
    pub model_settings: Option<ModelSettings>,
    /// Edit the model input just before each call (Python: `RunConfig.call_model_input_filter`).
    ///
    /// Named with the `model_` prefix like `model_ref`/`model_provider`/`model_settings`, not
    /// bare `input_filter`: `HandoffOptions.input_filter` is a different, one-shot rewrite that
    /// runs once when a handoff happens, not before every model call.
    ///
    /// This is the only request-rewriting hook: to compose several rewrites, chain them inside the
    /// one closure (each step reads the previous step's output).
    #[setter]
    pub model_input_filter: Option<CallModelInputFilter>,
    /// Whether reasoning item ids are kept in the input the runner builds, wherever a run's items
    /// become the next model input: the next turn of this same run, `RunResult::to_input_list()`
    /// (no `session` needed for either), and a save to [`RunOptions::session`] when one is set
    /// (Python: `RunConfig.reasoning_item_id_policy`; default `true`, matching Python's default).
    pub keep_reasoning_id: bool,
    /// Trace naming, ids and sensitive-data policy.
    #[setter]
    pub tracing: TracingOptions,
    /// Conversation memory (Python: `Runner.run(session=...)`).
    ///
    /// History is prepended to a fresh run's input. When the run finishes (not when it pauses
    /// for approval, and not on error) its input and new items are appended. After an approval
    /// pause, pass the same session to [`crate::run::Runner::run_state`] so the resumed run is saved.
    ///
    /// `#[setter(some)]`: the setter takes `Arc<dyn Session>` and stores `Some(..)`, so
    /// `.session(Arc::clone(&session))` and `.session(Arc::new(InMemorySession::..))` both work
    /// (the second through unsizing coercion, which a generic `impl Into<..>` parameter would
    /// disable). Clearing is `options.session = None`.
    #[setter(some)]
    pub session: Option<Arc<dyn Session>>,
    /// Merge the session's stored history with the new input (Python:
    /// `RunConfig.session_input_callback`).
    ///
    /// Only runs when [`RunOptions::session`] is set: without a session there is no stored
    /// history to merge, so this callback is never invoked.
    pub session_input_callback: Option<SessionInputCallback>,
    /// Session read settings for this run, overlaid on the session's own
    /// (Python: `RunConfig.session_settings`). Also only meaningful alongside
    /// [`RunOptions::session`].
    pub session_settings: Option<SessionSettings>,
    /// What a handoff passes on.
    #[setter]
    pub handoff: HandoffOptions,
    /// How tool calls are executed and reported.
    ///
    /// Named `tool_options`, not the bare `tools` [`Agent::tools`](crate::agent::Agent::tools)
    /// uses: that field is the tool list itself (`Vec<FunctionTool>`), this one is execution
    /// policy (concurrency, name-collision handling, error formatting) -- same word, unrelated
    /// shape, so `.tools(x)` on one or the other would read the same while meaning something
    /// different.
    #[setter]
    pub tool_options: ToolOptions,
    /// Input guardrails applied to the run (Python: `RunConfig.input_guardrails`).
    ///
    /// `#[setter(push, name = "input_guardrail")]`: the chain method appends one guardrail (the
    /// singular name says so); replacing the whole list is field assignment.
    #[setter(push, name = "input_guardrail")]
    pub input_guardrails: Vec<InputGuardrail>,
    /// Output guardrails applied to the run (Python: `RunConfig.output_guardrails`).
    ///
    /// `#[setter(push, name = "output_guardrail")]`, the mirror of
    /// [`RunOptions::input_guardrail`].
    #[setter(push, name = "output_guardrail")]
    pub output_guardrails: Vec<OutputGuardrail>,
    /// Typed business data, one value per type (Rust-only; see [`Extensions`]).
    ///
    /// [`RunOptions::insert_context`] is how a value gets inserted here, under its own
    /// concrete type; there is no separate storage.
    pub extensions: Extensions,
    /// Run-level lifecycle hooks (Python: `Runner.run(hooks=...)`).
    ///
    /// `#[setter(some)]`, for the same unsizing reason as [`RunOptions::session`].
    #[setter(some)]
    pub hooks: Option<Arc<dyn RunHooks>>,
    /// Handlers that turn run errors into a final output (Python: `error_handlers=`).
    pub error_handlers: RunErrorHandlers,
    /// Previous Responses API response id (server-side conversation continuity; distinct from
    /// [`RunOptions::session`], which is the client-side history).
    pub previous_response_id: Option<String>,
    /// Conversation id (server-side conversation continuity; see
    /// [`RunOptions::previous_response_id`]).
    pub conversation_id: Option<String>,
    /// The environment this run executes in: default provider, tracing switch and processors,
    /// handoff history markers. `None` uses [`Runtime::global()`].
    #[setter]
    pub runtime: Option<Runtime>,
    /// Cancels the run when triggered. Tools see a child of it
    /// ([`ToolContext::cancellation`](crate::ToolContext::cancellation)).
    ///
    /// Once cancelled the run stops at the next safe point: a model call in flight is dropped,
    /// tool calls that were already running finish (they can watch the token to return sooner)
    /// and their outputs are recorded, calls that had not started get a "cancelled" output, and
    /// the run returns `Ok` with [`RunResult::status`](crate::result::RunResult::status) set to
    /// [`RunStatus::Cancelled`](crate::result::RunStatus::Cancelled). Agents used as tools share
    /// the token.
    #[setter(name = "cancellation_token")]
    pub cancellation: Option<CancellationToken>,
}

/// Workflow name used for tracing when the caller sets none.
pub(crate) const DEFAULT_WORKFLOW_NAME: &str = "Agent workflow";

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_turns: Some(DEFAULT_MAX_TURNS),
            model_ref: None,
            model_provider: None,
            model_settings: None,
            model_input_filter: None,
            keep_reasoning_id: true,
            tracing: TracingOptions::new().workflow_name(DEFAULT_WORKFLOW_NAME),
            session: None,
            session_input_callback: None,
            session_settings: None,
            handoff: HandoffOptions::default(),
            tool_options: ToolOptions::default(),
            input_guardrails: Vec::new(),
            output_guardrails: Vec::new(),
            extensions: Extensions::new(),
            hooks: None,
            error_handlers: RunErrorHandlers::default(),
            previous_response_id: None,
            conversation_id: None,
            runtime: None,
            cancellation: None,
        }
    }
}

impl RunOptions {
    /// Options with the defaults of [`RunOptions::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a typed value that tools, guardrails and hooks read with `ctx.get::<T>()`.
    ///
    /// A second value of the same type replaces the first. Named for what it does to
    /// [`RunOptions::extensions`] rather than `with_context`: `with_` only said "somehow combine",
    /// while `context` collided with [`RunContextWrapper`] and with an agent's instructions. It
    /// also absorbed the old `context(..)` (Python: `context=`), a pure forward to this same
    /// insert.
    #[must_use]
    pub fn insert_context<T: std::any::Any + Send + Sync>(mut self, value: T) -> Self {
        self.extensions.insert(value);
        self
    }

    /// Remove the turn limit (Python: `max_turns=None`).
    ///
    /// The derived `max_turns(..)` writes `Some(turns)`; this is the only way to say "no limit"
    /// and it names the state instead of passing `None` through a `usize` setter.
    #[must_use]
    pub fn unlimited_turns(mut self) -> Self {
        self.max_turns = None;
        self
    }

    /// The run context handed to tools and hooks: the extensions, which
    /// [`RunOptions::insert_context`] inserts into like any other typed value.
    pub(crate) fn run_context(&self) -> RunContextWrapper {
        let context = RunContextWrapper::from_extensions(self.extensions.clone());
        match &self.cancellation {
            Some(token) => context.with_cancellation(token.clone()),
            None => context,
        }
    }
}

impl std::fmt::Debug for RunOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunOptions")
            .field("max_turns", &self.max_turns)
            .field("model_ref", &self.model_ref)
            .field("has_model_provider", &self.model_provider.is_some())
            .field("model_settings", &self.model_settings)
            .field("has_model_input_filter", &self.model_input_filter.is_some())
            .field("keep_reasoning_id", &self.keep_reasoning_id)
            .field("tracing", &self.tracing)
            .field("has_session", &self.session.is_some())
            .field(
                "has_session_input_callback",
                &self.session_input_callback.is_some(),
            )
            .field("session_settings", &self.session_settings)
            .field("handoff", &self.handoff)
            .field("tool_options", &self.tool_options)
            .field("input_guardrails", &self.input_guardrails.len())
            .field("output_guardrails", &self.output_guardrails.len())
            .field("extensions", &self.extensions)
            .field("has_hooks", &self.hooks.is_some())
            .field(
                "has_max_turns_handler",
                &self.error_handlers.max_turns.is_some(),
            )
            .field(
                "has_model_refusal_handler",
                &self.error_handlers.model_refusal.is_some(),
            )
            .field(
                "has_invalid_final_output_handler",
                &self.error_handlers.invalid_final_output.is_some(),
            )
            .field("previous_response_id", &self.previous_response_id)
            .field("conversation_id", &self.conversation_id)
            .field("has_runtime", &self.runtime.is_some())
            .field("has_cancellation", &self.cancellation.is_some())
            .finish()
    }
}

fn flag<T>(slot: &Option<T>) -> &'static str {
    if slot.is_some() {
        "set"
    } else {
        "unset"
    }
}

/// How the run is traced (Python: `RunConfig.tracing_disabled`, `workflow_name`, `trace_id`,
/// `group_id`, `trace_metadata`, `trace_include_sensitive_data`, `tracing`).
#[derive(Debug, Clone, Setters)]
#[setters(all)]
pub struct TracingOptions {
    /// Override this run's tracing switch (Python: `RunConfig.tracing_disabled`).
    ///
    /// `None` inherits whatever [`crate::Runtime`] this run executes on has set
    /// ([`crate::Runtime::tracing_disabled`], global by default); `Some(_)` overrides it for this
    /// run only. See [`TracingOptions::disabled_override`].
    pub disabled: Option<bool>,
    /// Workflow name for the root trace.
    ///
    /// `#[setter(into)]`: `.workflow_name("x")` takes a bare `&str` directly, where the default
    /// `Option<T>` form would need `.workflow_name("x".to_string())`
    /// (`Option<String>: From<&str>` does not exist). The trade-off is that `.workflow_name(None)`
    /// does not compile; `options.workflow_name = None` still works, the field is `pub`.
    #[setter(into)]
    pub workflow_name: Option<String>,
    /// Reuse this trace id instead of generating one (Python: `RunConfig.trace_id`).
    ///
    /// `#[setter(into)]` for the same reason as [`TracingOptions::workflow_name`].
    #[setter(into)]
    pub trace_id: Option<String>,
    /// Grouping identifier for the trace, e.g. a chat thread id (Python: `RunConfig.group_id`).
    ///
    /// `#[setter(into)]` for the same reason as [`TracingOptions::workflow_name`].
    #[setter(into)]
    pub group_id: Option<String>,
    /// Extra metadata attached to the trace (Python: `RunConfig.trace_metadata`).
    pub metadata: Option<Value>,
    /// Whether tool inputs/outputs and model payloads may be recorded
    /// (Python: `RunConfig.trace_include_sensitive_data`).
    pub include_sensitive_data: bool,
    /// Whether the runner wraps the run in a task span and each turn in a turn span
    /// (Python: `RunConfig.tracing.include_task_and_turn_spans`; `None` means true).
    pub include_task_and_turn_spans: Option<bool>,
}

impl Default for TracingOptions {
    fn default() -> Self {
        Self {
            disabled: None,
            workflow_name: None,
            trace_id: None,
            group_id: None,
            metadata: None,
            include_sensitive_data: default_trace_include_sensitive_data(),
            include_task_and_turn_spans: None,
        }
    }
}

impl TracingOptions {
    /// Group with the defaults (tracing on, sensitive data per the environment default).
    pub fn new() -> Self {
        Self::default()
    }

    /// This run's own tracing-disabled override, or `false` (no override) when unset.
    ///
    /// This is *not* "is tracing disabled for this run" -- the `Runtime` this run executes on can
    /// still force tracing off independently; [`crate::tracing::tracing_disabled`] folds both
    /// together (the runtime's own switch, read where the run's scope is entered, is OR'd with
    /// whichever of this value every later span read sees). This accessor only resolves the
    /// `Option` for the places that feed it into that mechanism.
    pub fn disabled_override(&self) -> bool {
        self.disabled.unwrap_or(false)
    }

    /// Whether task and turn spans are created, per [`include_task_and_turn_spans`](Self::include_task_and_turn_spans)
    /// (default: true).
    pub fn includes_task_and_turn_spans(&self) -> bool {
        self.include_task_and_turn_spans.unwrap_or(true)
    }
}

/// What a handoff passes on (Python: `RunConfig.nest_handoff_history`,
/// `handoff_history_mapper`, `handoff_input_filter`).
#[derive(Clone, Default, Setters)]
#[setters(all)]
pub struct HandoffOptions {
    /// Compact earlier history into summary messages when handing off
    /// (Python: `RunConfig.nest_handoff_history`, opt-in, default false).
    pub nest_history: bool,
    /// Custom mapper for the nested history (Python: `RunConfig.handoff_history_mapper`);
    /// only used when nesting is on.
    pub history_mapper: Option<HandoffHistoryMapper>,
    /// Default filter for every handoff without its own (Python: `RunConfig.handoff_input_filter`).
    pub input_filter: Option<HandoffInputFilter>,
}

impl HandoffOptions {
    /// Group with every field unset.
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for HandoffOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HandoffOptions")
            .field("nest_history", &self.nest_history)
            .field("history_mapper", &flag(&self.history_mapper))
            .field("input_filter", &flag(&self.input_filter))
            .finish()
    }
}

/// How tool calls are executed and reported (Python: `RunConfig.tool_not_found_behavior`,
/// `tool_execution` (its only field folded in as [`ToolOptions::max_concurrency`]),
/// `tool_name_collision_policy`, `tool_error_formatter`, `output_guardrail_blocked_message`).
#[derive(Clone, Default, Setters)]
#[setters(all)]
pub struct ToolOptions {
    /// Behavior when the model calls an unknown tool (Python: `RunConfig.tool_not_found_behavior`).
    pub not_found_behavior: ToolNotFoundBehavior,
    /// At most this many tool calls of one turn run at once; `None` starts them all
    /// (Python: `RunConfig.tool_execution.max_function_tool_concurrency`). Must be at least 1.
    ///
    /// The `max_function_tool_` prefix Python wraps this in only exists because it sits on a
    /// shared `ToolExecutionConfig`; here the group is already `ToolOptions`, so `max_concurrency`
    /// says the same thing without restating the parent.
    pub max_concurrency: Option<usize>,
    /// Collision handling for tool and handoff names (Python: `tool_name_collision_policy`).
    pub name_collision_policy: ToolNameCollisionPolicy,
    /// Customize approval-rejection and tool-not-found messages
    /// (Python: `RunConfig.tool_error_formatter`).
    ///
    /// Has its own hand-written setter below, taking an async closure and wrapping it into the
    /// `Arc<dyn Fn>` the field actually stores; the derived setter would take the already-wrapped
    /// `ToolErrorFormatter` directly, which is one extra step for every caller.
    #[setter(skip)]
    pub error_formatter: Option<ToolErrorFormatter>,
    /// Placeholder shown instead of a tool output that an output guardrail rejected
    /// (Python: `RunConfig.output_guardrail_blocked_message`).
    pub guardrail_blocked_message: Option<OutputGuardrailBlockedMessage>,
}

impl ToolOptions {
    /// Group with the defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Install a [`ToolErrorFormatter`] from an async closure.
    #[must_use]
    pub fn error_formatter<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(ToolErrorFormatterArgs) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<String>> + Send + 'static,
    {
        self.error_formatter = Some(Arc::new(move |args| Box::pin(f(args))));
        self
    }
}

impl std::fmt::Debug for ToolOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolOptions")
            .field("not_found_behavior", &self.not_found_behavior)
            .field("max_concurrency", &self.max_concurrency)
            .field("name_collision_policy", &self.name_collision_policy)
            .field("error_formatter", &flag(&self.error_formatter))
            .field("guardrail_blocked_message", &self.guardrail_blocked_message)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `#[setter(into)]` on `Option<String>` takes `impl Into<String>`, so a `&str` literal works
    /// directly. The default `Option<T>` form would need `.to_string()`, because
    /// `Option<String>: From<&str>` does not exist.
    #[test]
    fn setter_into_accepts_a_bare_str() {
        let t = TracingOptions::default().workflow_name("support");
        assert_eq!(t.workflow_name.as_deref(), Some("support"));

        // Anything else that converts into `String` works too, e.g. an owned value.
        let t = TracingOptions::default().trace_id(String::from("t-1"));
        assert_eq!(t.trace_id.as_deref(), Some("t-1"));
    }

    /// The trade-off of `#[setter(into)]`: no `None`. Clearing is still possible, the field is
    /// `pub`; this test pins that the field assignment path stays open.
    #[test]
    fn setter_into_fields_still_clear_by_assignment() {
        let mut t = TracingOptions::default().workflow_name("support");
        t.workflow_name = None;
        assert_eq!(t.workflow_name, None);
    }

    /// `model` is derived from `model_ref` via `#[setter(into, name = "model")]`: the method keeps
    /// its short name, and accepts every shape `ModelRef` converts from.
    #[test]
    fn model_accepts_a_name_or_an_instance() {
        let options = RunOptions::new().model("gpt-4o");
        assert!(options.model_ref.is_some());

        let options = RunOptions::new().model(String::from("gpt-4o"));
        assert!(options.model_ref.is_some());
    }

    /// `#[setter(push)]` appends one element; the whole vector is still replaced by field
    /// assignment. Both guardrail fields use it, under the singular method name.
    #[test]
    fn push_setters_append_instead_of_replacing() {
        let allow = |name: &'static str| {
            crate::guardrail::input_guardrail(name, |_ctx, _agent, _input| async move {
                crate::guardrail::GuardrailFunctionOutput::pass(serde_json::Value::Null)
            })
        };
        let options = RunOptions::new()
            .input_guardrail(allow("first"))
            .input_guardrail(allow("second"));
        assert_eq!(options.input_guardrails.len(), 2);
    }

    /// `#[setter(some)]` takes the inner type, so a bare `Arc<dyn Trait>` is accepted and the
    /// caller does not write `Some`. `None` cannot go through this method; the field is `pub`.
    #[test]
    fn some_setter_takes_a_bare_trait_object() {
        // `shared()` hands back `Arc<InMemorySession>`, a concrete type: the setter accepts it
        // through unsizing coercion, which is exactly what a generic parameter would break.
        let options = RunOptions::new().session(crate::memory::InMemorySession::shared("s"));
        assert!(options.session.is_some());
    }

    /// `tool_options` is the name; the bare `tools` belongs to `Agent` and holds a different
    /// thing, so the two must not both be reachable under that word.
    #[test]
    fn tool_options_keeps_its_own_name() {
        let options = RunOptions::new().tool_options(ToolOptions::default().max_concurrency(4));
        assert_eq!(options.tool_options.max_concurrency, Some(4));
    }

    /// `unlimited_turns` stays hand-written: the derived `max_turns(..)` cannot express "no
    /// limit", since it takes a `usize` and wraps it in `Some`.
    #[test]
    fn unlimited_turns_clears_the_limit() {
        let options = RunOptions::new().max_turns(3);
        assert_eq!(options.max_turns, Some(3));
        assert_eq!(options.unlimited_turns().max_turns, None);
    }
}
