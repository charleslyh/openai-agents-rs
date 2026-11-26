//! The agent loop (Python: `run.py::_run_impl` and `run_internal/run_loop.py`):
//! one iteration per model call, with tools, handoffs, guardrails and session saving.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc;

use crate::agent::Agent;
use crate::error::AgentsError;
use crate::items::{InputLike, ItemHelpers};
use crate::memory::prepare_input_with_session;
use crate::result::{RunResult, StreamingSnapshot};
use crate::run_state::RunState;
use crate::stream_events::StreamEvent;
use crate::tool::Tool;
use crate::tool_guardrails::{ToolInputGuardrailResult, ToolOutputGuardrailResult};

use super::config::RunOptions;
use super::session_writer::SessionWriter;
use super::turn::validate_run_options;
use super::turn_loop::{LoopInit, TurnLoop};

tokio::task_local! {
    pub(crate) static NESTED_RESUME_STATES: RefCell<HashMap<String, RunState>>;
}

/// Take a nested resume state for an outer tool call id (used by `Agent.as_tool`).
pub(crate) fn take_nested_resume_state(call_id: &str) -> Option<RunState> {
    NESTED_RESUME_STATES
        .try_with(|cell| cell.borrow_mut().remove(call_id))
        .ok()
        .flatten()
}

/// Tool guardrail results collected while a run executes tools.
#[derive(Debug, Default)]
pub(crate) struct ToolGuardrailLog {
    pub(crate) input: Vec<ToolInputGuardrailResult>,
    pub(crate) output: Vec<ToolOutputGuardrailResult>,
}

pub(crate) type SharedToolGuardrailLog = Arc<Mutex<ToolGuardrailLog>>;

pub(crate) type EventTx = mpsc::Sender<Result<StreamEvent, AgentsError>>;

/// A spawned child task that is aborted when its owner goes away.
///
/// `tokio::spawn` detaches: dropping a `JoinHandle` leaves the task running. A run that is
/// cancelled (`CancelMode::Immediate` aborts the run task, which drops its futures) or fails
/// must not leave its input guardrails or event forwarder running, so children are held in this
/// wrapper. Awaiting it behaves like awaiting the handle.
pub(super) struct AbortOnDrop<T>(pub(super) tokio::task::JoinHandle<T>);

impl<T> std::future::Future for AbortOnDrop<T> {
    type Output = Result<T, tokio::task::JoinError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.0).poll(cx)
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        // A no-op once the task has finished.
        self.0.abort();
    }
}

pub(crate) enum LoopStart {
    /// `prepared` is the model input built from the session, when there is one.
    Fresh {
        input: InputLike,
        prepared: Option<Vec<Value>>,
    },
    /// Boxed: a `RunState` carries the whole paused transcript, and `Fresh` is tiny, so the
    /// unboxed variant made every `LoopStart` as large as a run snapshot.
    Resume { state: Box<RunState> },
}

pub(crate) async fn emit(tx: &Option<EventTx>, event: StreamEvent) {
    if let Some(tx) = tx {
        let _ = tx.send(Ok(event)).await;
    }
}

/// Report the run's boundaries to the hooks, then run the loop.
pub(crate) async fn run_loop(
    starting_agent: Arc<Agent>,
    start: LoopStart,
    options: RunOptions,
    events: Option<EventTx>,
    snapshot: Option<Arc<Mutex<StreamingSnapshot>>>,
) -> Result<RunResult, AgentsError> {
    let hooks = options.hooks.clone();
    if let LoopStart::Fresh { input, .. } = &start {
        if let Some(hooks) = &hooks {
            hooks.on_run_start(starting_agent.as_ref(), input).await;
        }
    }
    let hook_agent = Arc::clone(&starting_agent);
    let outcome = run_loop_body(starting_agent, start, options, events, snapshot).await;
    if let Some(hooks) = &hooks {
        hooks.on_run_end(hook_agent.as_ref(), &outcome).await;
    }
    outcome
}

/// Run the loop with the run's tracing switch in scope.
///
/// Spans created anywhere inside the run must respect `RunConfig.tracing_disabled`, not just
/// the global switch (Python: `RunConfig.tracing_disabled` short-circuits the whole trace).
async fn run_loop_body(
    starting_agent: Arc<Agent>,
    start: LoopStart,
    options: RunOptions,
    events: Option<EventTx>,
    snapshot: Option<Arc<Mutex<StreamingSnapshot>>>,
) -> Result<RunResult, AgentsError> {
    let run_tracing_disabled = options.run_config.tracing.disabled;
    let runtime = options.runtime.clone();
    let session = options.session.clone();
    let reasoning_policy = options.run_config.model.reasoning_item_id_policy;
    // Python (`prepare_input_with_session`): stored history comes before the new input.
    let mut writer = session
        .clone()
        .map(|s| SessionWriter::new(s, reasoning_policy));
    let start = match (start, &session) {
        (LoopStart::Fresh { input, .. }, Some(session)) => {
            let (prepared, to_save) = prepare_input_with_session(
                session.as_ref(),
                options.run_config.session.settings,
                options.run_config.session.input_callback.as_ref(),
                ItemHelpers::input_to_new_input_list(&input),
            )
            .await?;
            if let Some(writer) = writer.as_mut() {
                writer.pending_input = Some(to_save);
            }
            LoopStart::Fresh {
                input,
                prepared: Some(prepared),
            }
        }
        (LoopStart::Resume { state }, Some(_)) => {
            if let Some(writer) = writer.as_mut() {
                // A state from before turn-by-turn saving has saved nothing: save it all now.
                writer.saved_items = state.session_saved_items;
                writer.pending_input = (!state.session_input_saved)
                    .then(|| ItemHelpers::input_to_new_input_list(&state.input));
            }
            LoopStart::Resume { state }
        }
        (start, _) => start,
    };
    let tool_guardrail_log = SharedToolGuardrailLog::default();
    if let LoopStart::Resume { state } = &start {
        // Results from before the pause belong to the resumed run's result too.
        let mut log = tool_guardrail_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.input = state.tool_input_guardrail_results.clone();
        log.output = state.tool_output_guardrail_results.clone();
    }
    let runtime = runtime.unwrap_or_else(crate::runtime::Runtime::current);
    let mut result = runtime
        .clone()
        .run_scope(
            run_tracing_disabled,
            run_loop_inner(
                starting_agent,
                start,
                options,
                events,
                snapshot,
                Arc::clone(&tool_guardrail_log),
                writer.as_mut(),
            ),
        )
        .await?;
    {
        let mut log = tool_guardrail_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        result.tool_input_guardrail_results = std::mem::take(&mut log.input);
        result.tool_output_guardrail_results = std::mem::take(&mut log.output);
    }
    result.reasoning_item_id_policy = reasoning_policy;
    if let Some(writer) = writer.as_mut() {
        if result.interruptions.is_empty() {
            // The run's trace has ended by now, so work a session does here (a compaction
            // summary, say) must not emit spans of its own.
            runtime
                .run_scope(true, writer.flush(&result.new_items))
                .await?;
        } else if let Some(snapshot) = result.interrupt_state.as_mut() {
            // A paused run keeps the turn in flight out of the session until it is
            // resumed; remember how far it got so the resume saves only the rest.
            snapshot.session_saved_items = writer.saved_items;
            snapshot.session_input_saved = writer.pending_input.is_none();
        }
    }
    Ok(result)
}

/// Check every tool and capability reachable from `root` for the types it declared via
/// `Tool::requires` / `CapabilityParts::require`.
///
/// Walks handoff targets too (agent graphs can be cyclic, so names are visited once) and reports
/// the first missing type with the agent, the tool or capability, and the type, so the fix is
/// obvious: add the value with `RunOptions::with(value)`.
fn validate_tool_requirements(
    root: &Agent,
    extensions: &crate::extensions::Extensions,
) -> Result<(), AgentsError> {
    let missing_in = |requires: &[crate::extensions::TypeRequirement]| {
        requires
            .iter()
            .find(|requirement| !extensions.contains_type(requirement.type_id()))
            .copied()
    };
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(agent) = stack.pop() {
        if !seen.insert(agent.name.clone()) {
            continue;
        }
        let tools = agent
            .local_tools()
            .map(|tool| (format!("tool `{}`", tool.name), tool.requires()));
        let capabilities = agent.capabilities().iter().map(|c| {
            (
                format!("capability `{}`", c.name()),
                c.parts().requires.as_slice(),
            )
        });
        for (owner, requires) in tools.chain(capabilities) {
            let Some(missing) = missing_in(requires) else {
                continue;
            };
            let held = extensions.known_type_names();
            let held = if held.is_empty() {
                "the run holds no extensions".to_string()
            } else {
                format!("the run holds: {}", held.join(", "))
            };
            return Err(crate::error::UserError::new(format!(
                "{owner} of agent `{}` requires a value of type `{}`, but the run does not \
                 carry one ({held}); add it with `RunOptions::with(value)`",
                agent.name,
                missing.type_name(),
            ))
            .into());
        }
        for handoff in &agent.handoffs {
            stack.push(handoff.agent.as_ref());
        }
    }
    Ok(())
}

/// Validate the options, open the run's trace and drive the turn loop.
async fn run_loop_inner(
    starting_agent: Arc<Agent>,
    start: LoopStart,
    options: RunOptions,
    events: Option<EventTx>,
    snapshot: Option<Arc<Mutex<StreamingSnapshot>>>,
    tool_guardrail_log: SharedToolGuardrailLog,
    session_writer: Option<&mut SessionWriter>,
) -> Result<RunResult, AgentsError> {
    let max_tool_concurrency = validate_run_options(&options)?;
    // Rust-only: a tool that declared `Tool::requires` must find its type before the first model
    // turn, not from inside the call. Reported like the other option errors, before any work.
    validate_tool_requirements(&starting_agent, options.run_context().extensions())?;
    let workflow = options
        .run_config
        .tracing
        .workflow_name
        .clone()
        .unwrap_or_else(|| super::config::DEFAULT_WORKFLOW_NAME.into());

    // Python: `trace(workflow_name, trace_id=..., group_id=..., metadata=...)`. A disabled run
    // still builds the guard, but it is inactive so no events reach the processors.
    let _root = crate::tracing::trace_with_config(
        &workflow,
        crate::tracing::TraceConfig {
            trace_id: options.run_config.tracing.trace_id.clone(),
            group_id: options.run_config.tracing.group_id.clone(),
            metadata: options.run_config.tracing.metadata.clone(),
        },
    );

    TurnLoop::new(LoopInit {
        starting_agent,
        start,
        options,
        events,
        snapshot,
        tool_guardrail_log,
        session_writer,
        workflow,
        max_tool_concurrency,
    })?
    .run()
    .await
}
