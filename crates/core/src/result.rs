//! Run results (Python: `agents.result` subset).

use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc;

use crate::agent::Agent;
use crate::error::AgentsError;
use crate::guardrail::{InputGuardrailResult, OutputGuardrailResult};
use crate::items::{
    InputLike, ItemHelpers, ModelResponse, ResponseInputItem, RunItem, ToolInterruptionItem,
};
use crate::model_settings::ModelSettings;
use tokio_util::sync::CancellationToken;

use crate::run_state::{ResolutionStore, RunState};
use crate::stream_events::StreamEvent;
use crate::tool_guardrails::{ToolInputGuardrailResult, ToolOutputGuardrailResult};
use crate::usage::Usage;

/// Result of a completed or interrupted `Runner::run` (Python: `RunResult`).
///
/// A value of this type is a snapshot of the run at one point in time, not necessarily its last
/// one: [`Self::status`] tells you which snapshot you are holding — a finished answer
/// ([`RunStatus::Completed`]), a pause waiting on a human ([`RunStatus::Interrupted`]), or a
/// cancellation ([`RunStatus::Cancelled`]) — and the rest of the fields are always populated with
/// whatever the run had produced up to that point, regardless of which one it is.
#[derive(Debug, Clone)]
pub struct RunResult {
    /// Original input.
    pub input: InputLike,
    /// New items generated during the run. `Arc`-wrapped so [`Self::to_state`] hands this list
    /// to the resulting [`RunState`] by reference count instead of a deep copy.
    pub new_items: Arc<Vec<RunItem>>,
    /// Raw model responses. Same `Arc` sharing as [`Self::new_items`].
    pub raw_responses: Arc<Vec<ModelResponse>>,
    /// Final output (string or JSON value). `Null` unless [`Self::status`] is
    /// [`RunStatus::Completed`].
    pub final_output: Value,
    /// Last agent that ran (Python: `RunResult.last_agent`).
    pub last_agent: Arc<Agent>,
    /// Name of the last agent that ran.
    pub last_agent_name: String,
    /// Max turns configured for the run.
    pub max_turns: Option<usize>,
    /// Aggregated usage across raw responses.
    pub usage: Usage,
    /// Tool calls waiting for a resolution (Python: `interruptions`). Non-empty exactly when
    /// [`Self::status`] is [`RunStatus::Interrupted`].
    pub interruptions: Vec<ToolInterruptionItem>,
    /// Results of the input guardrails that ran (Python: `input_guardrail_results`).
    pub input_guardrail_results: Vec<InputGuardrailResult>,
    /// Results of the output guardrails that ran (Python: `output_guardrail_results`).
    pub output_guardrail_results: Vec<OutputGuardrailResult>,
    /// Results of the tool input guardrails that ran (Python: `tool_input_guardrail_results`).
    pub tool_input_guardrail_results: Vec<ToolInputGuardrailResult>,
    /// Results of the tool output guardrails that ran (Python: `tool_output_guardrail_results`).
    pub tool_output_guardrail_results: Vec<ToolOutputGuardrailResult>,
    /// The `RunConfig.reasoning_item_id_policy` this run used, applied by [`Self::to_input_list`].
    pub reasoning_item_id_policy: Option<crate::items::ReasoningItemIdPolicy>,
    /// Turns the run took.
    pub(crate) turns: usize,
    /// Where `final_output` came from.
    pub(crate) output_origin: OutputOrigin,
    /// The output guardrail whose transform replaced `final_output`, if one did.
    pub(crate) rewritten_by: Option<String>,
    /// The run was cancelled ([`RunOptions::cancellation_token`](crate::RunOptions::cancellation_token))
    /// before it produced a final output. Set only through [`Self::status`]; see
    /// [`RunStatus::Cancelled`].
    pub(crate) cancelled: bool,
    /// Internal snapshot used by [`Self::to_state`] when interrupted.
    pub(crate) interrupt_state: Option<InterruptSnapshot>,
}

/// Fields needed to rebuild [`RunState`] after an interruption.
#[derive(Debug, Clone)]
pub(crate) struct InterruptSnapshot {
    pub(crate) starting_agent_name: String,
    /// Fingerprint of the starting agent's graph at the pause (X-011).
    pub(crate) agent_graph: Option<String>,
    pub(crate) current_input_items: Arc<Vec<ResponseInputItem>>,
    pub(crate) turn: usize,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) model_settings: ModelSettings,
    pub(crate) pending_response: ModelResponse,
    pub(crate) resolutions: ResolutionStore,
    pub(crate) nested_agent_runs: std::collections::HashMap<String, RunState>,
    /// How many `generated_items` the session already holds (see [`RunState`]).
    pub session_saved_items: usize,
    /// Whether the run's input is already in the session.
    pub session_input_saved: bool,
    /// Input guardrail results gathered before the pause.
    pub input_guardrail_results: Vec<crate::guardrail::InputGuardrailResult>,
    /// Deferred capabilities loaded before the pause, as `(agent, capability)`.
    pub loaded_capabilities: Vec<(String, String)>,
}

/// Which kind of snapshot a [`RunResult`] is (Rust-only; replaces the Python-style `is_interrupted`
/// / `is_cancelled` pair with one classification).
///
/// There is no `Failed` variant here: a failed run never returns a [`RunResult`] at all — it is
/// the `Err` side of `Runner::run`'s `Result`, or [`RunFailure`] as the `Err` side of a streamed
/// run's terminal event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RunStatus {
    /// The run produced a final output ([`RunResult::final_output`]).
    Completed,
    /// The run paused for a tool resolution ([`RunResult::interruptions`]); resume with
    /// [`RunResult::to_state`].
    Interrupted,
    /// The run was cancelled before it produced a final output.
    Cancelled,
}

impl RunStatus {
    /// Wire name: `completed`, `interrupted` or `cancelled`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Interrupted => "interrupted",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Where the final output of a run came from.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputOrigin {
    /// A message the model wrote; it was streamed as a `message_output_created` event.
    Message,
    /// Tool results became the answer without another model call (`tool_use_behavior`). No
    /// message event carries it.
    ToolResults {
        /// The calls whose results were used, as in the `tool_output` events already sent. Empty
        /// when the behavior computed the output without naming a call.
        call_ids: Vec<String>,
    },
}

/// Why a streamed run ended without a [`RunResult`] (Rust-only): the background task failed, or
/// [`RunResultStreaming::cancel`] with [`CancelMode::Immediate`] tore it down before it could
/// produce one. The `Err` side of a streamed run's terminal event.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunFailure {
    /// The class of the error.
    pub kind: ErrorKind,
    /// The error's message.
    pub message: String,
    /// Usage aggregated over every model call before the run stopped.
    pub usage: Usage,
    /// Turns the run took before it stopped.
    pub turns: usize,
    /// Name of the agent that was running when the run stopped.
    pub last_agent_name: String,
    /// Id of the last model response, when the provider sent one.
    pub last_response_id: Option<String>,
}

/// The class of a run's error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The turn limit was exceeded.
    MaxTurns,
    /// An input, output or tool guardrail halted the run.
    Guardrail,
    /// [`RunResultStreaming::cancel`] with [`CancelMode::Immediate`] tore the run down before it
    /// could produce a [`RunResult`] (Rust-only: a cooperative cancel, as in
    /// [`RunOptions::cancellation_token`](crate::RunOptions::cancellation_token), still produces
    /// one — see [`RunStatus::Cancelled`] — this variant is only for the immediate, out-of-task
    /// teardown that cannot).
    Cancelled,
    /// Any other error.
    Other,
}

impl From<&AgentsError> for ErrorKind {
    fn from(error: &AgentsError) -> Self {
        match error {
            AgentsError::MaxTurns(_) => Self::MaxTurns,
            AgentsError::InputGuardrailTripwire(_)
            | AgentsError::OutputGuardrailTripwire(_)
            | AgentsError::ToolInputGuardrailTripwire(_)
            | AgentsError::ToolOutputGuardrailTripwire(_) => Self::Guardrail,
            _ => Self::Other,
        }
    }
}

impl RunResult {
    /// The last agent that ran (Python: `RunResult.last_agent`).
    ///
    /// After a handoff this is the agent the run was handed off to, not the starting agent.
    pub fn last_agent(&self) -> &Agent {
        self.last_agent.as_ref()
    }

    /// Classify this snapshot: completed, interrupted or cancelled.
    pub fn status(&self) -> RunStatus {
        if self.cancelled {
            RunStatus::Cancelled
        } else if !self.interruptions.is_empty() {
            RunStatus::Interrupted
        } else {
            RunStatus::Completed
        }
    }

    /// Turns the run took so far.
    pub fn turns(&self) -> usize {
        self.turns
    }

    /// Where [`Self::final_output`] came from.
    pub fn output_origin(&self) -> &OutputOrigin {
        &self.output_origin
    }

    /// The output guardrail whose transform replaced [`Self::final_output`], if one did.
    pub fn rewritten_by(&self) -> Option<&str> {
        self.rewritten_by.as_deref()
    }

    /// Parse the final output into a concrete type (Python: `final_output` is already typed
    /// via `output_type`).
    pub fn final_output_as<T: serde::de::DeserializeOwned>(&self) -> Result<T, AgentsError> {
        serde_json::from_value::<T>(self.final_output.clone()).map_err(|e| {
            AgentsError::tool(format!(
                "could not decode final output as {}: {e}",
                std::any::type_name::<T>()
            ))
        })
    }

    /// Convenience: last response id.
    pub fn last_response_id(&self) -> Option<&str> {
        self.raw_responses
            .last()
            .and_then(|r| r.response_id.as_deref())
    }

    /// Build a continuation input list (Python: `to_input_list`).
    ///
    /// Skips [`RunItem::ToolInterruption`] entries (they are not model inputs).
    pub fn to_input_list(&self) -> Vec<ResponseInputItem> {
        let mut items = ItemHelpers::input_to_new_input_list(&self.input);
        for item in self.new_items.iter() {
            if item.is_model_input() {
                items.push(crate::items::apply_reasoning_item_id_policy(
                    item.raw_item(),
                    self.reasoning_item_id_policy,
                ));
            }
        }
        items
    }

    /// Final output as a string when possible.
    pub fn final_output_as_str(&self) -> Option<&str> {
        self.final_output.as_str()
    }

    /// Convert an interrupted result into a resumable [`RunState`] (Python: `to_state`).
    pub fn to_state(&self) -> Result<RunState, AgentsError> {
        let snap = self.interrupt_state.as_ref().ok_or_else(|| {
            AgentsError::User(crate::error::UserError::new(
                "RunResult.to_state() requires a paused run with interruptions",
            ))
        })?;
        if self.interruptions.is_empty() {
            return Err(AgentsError::User(crate::error::UserError::new(
                "RunResult.to_state() requires non-empty interruptions",
            )));
        }
        Ok(RunState {
            input: self.input.clone(),
            starting_agent_name: snap.starting_agent_name.clone(),
            agent_graph: snap.agent_graph.clone(),
            current_agent_name: self.last_agent_name.clone(),
            // `current_input_items`/`generated_items`/`raw_responses` are `Arc`-wrapped on both
            // sides, so these three `.clone()` calls are reference-count bumps, not deep copies
            // of the conversation so far.
            current_input_items: snap.current_input_items.clone(),
            generated_items: self.new_items.clone(),
            raw_responses: self.raw_responses.clone(),
            usage: self.usage.clone(),
            max_turns: self.max_turns,
            turn: snap.turn,
            previous_response_id: snap.previous_response_id.clone(),
            model_settings: snap.model_settings.clone(),
            interruptions: self.interruptions.clone(),
            pending_response: snap.pending_response.clone(),
            resolutions: snap.resolutions.clone(),
            nested_agent_runs: snap.nested_agent_runs.clone(),
            session_saved_items: snap.session_saved_items,
            session_input_saved: snap.session_input_saved,
            loaded_capabilities: snap.loaded_capabilities.clone(),
            input_guardrail_results: self.input_guardrail_results.clone(),
            tool_input_guardrail_results: self.tool_input_guardrail_results.clone(),
            tool_output_guardrail_results: self.tool_output_guardrail_results.clone(),
        })
    }
}

/// Shared mutable snapshot for a streaming run.
#[derive(Debug, Default)]
pub struct StreamingSnapshot {
    /// Current agent name.
    pub current_agent_name: String,
    /// Current turn number.
    pub current_turn: usize,
    /// Whether the run finished.
    pub is_complete: bool,
    /// Final output once complete.
    pub final_output: Option<Value>,
    /// Items accumulated so far.
    pub new_items: Vec<RunItem>,
    /// Raw responses accumulated so far.
    pub raw_responses: Vec<ModelResponse>,
    /// Usage so far.
    pub usage: Usage,
    /// Pending interruptions when the stream paused for HITL.
    pub interruptions: Vec<ToolInterruptionItem>,
    /// Resumable state when the stream paused for HITL ([`RunResultStreaming::to_state`]).
    pub(crate) paused_state: Option<RunState>,
    /// Error if the background task failed after events stopped.
    pub error: Option<String>,
    /// A graceful cancel was requested: stop before the next turn begins.
    pub cancel_after_turn: bool,
    /// The run was cancelled, so `final_output` is intentionally absent.
    pub is_cancelled: bool,
}

impl StreamingSnapshot {
    /// A [`RunFailure`] from what the snapshot holds now, for a run that stopped without
    /// producing a [`RunResult`] (the background task failed, or an immediate cancel tore it
    /// down).
    pub(crate) fn to_failure(&self, kind: ErrorKind, message: impl Into<String>) -> RunFailure {
        RunFailure {
            kind,
            message: message.into(),
            usage: self.usage.clone(),
            turns: self.current_turn,
            last_agent_name: self.current_agent_name.clone(),
            last_response_id: self
                .raw_responses
                .last()
                .and_then(|r| r.response_id.clone()),
        }
    }
}

/// How [`RunResultStreaming::cancel`] stops a run (Python: `cancel(mode=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CancelMode {
    /// Stop now: the background task is aborted and the event queue is closed.
    #[default]
    Immediate,
    /// Let the current turn (model call and tool calls) finish, then stop before the next one.
    AfterTurn,
}

/// Streaming run handle (Python: `RunResultStreaming`).
pub struct RunResultStreaming {
    /// Live snapshot updated by the background loop.
    pub snapshot: Arc<Mutex<StreamingSnapshot>>,
    /// Max turns configured.
    pub max_turns: Option<usize>,
    rx: mpsc::Receiver<Result<StreamEvent, AgentsError>>,
    task: Option<tokio::task::JoinHandle<()>>,
    cancellation: Option<CancellationToken>,
    cancel_on_drop: bool,
    /// The `RunCompleted` of an immediate cancel: the run's task is gone, so the handle yields it.
    pending_terminal: Option<Result<RunResult, RunFailure>>,
}

impl RunResultStreaming {
    /// Create from channel + snapshot (used by `Runner::run_streamed`).
    pub(crate) fn new(
        snapshot: Arc<Mutex<StreamingSnapshot>>,
        max_turns: Option<usize>,
        rx: mpsc::Receiver<Result<StreamEvent, AgentsError>>,
    ) -> Self {
        Self {
            snapshot,
            max_turns,
            rx,
            task: None,
            cancellation: None,
            cancel_on_drop: false,
            pending_terminal: None,
        }
    }

    /// Remember the run's token so an immediate cancel can notify the tools.
    pub(crate) fn with_cancellation(mut self, token: CancellationToken) -> Self {
        self.cancellation = Some(token);
        self
    }

    /// Cancel the run immediately when this handle is dropped while the run is still going.
    ///
    /// Off by default, like Python: dropping the stream leaves the run going to completion (and
    /// spending tokens). Turn it on when a consumer that disappears (an SSE client that
    /// disconnected, a cancelled request) should stop the model and tool calls too.
    pub fn cancel_on_drop(mut self, enabled: bool) -> Self {
        self.cancel_on_drop = enabled;
        self
    }

    /// Remember the background task so [`cancel`](Self::cancel) can abort it.
    pub(crate) fn with_task(mut self, task: tokio::task::JoinHandle<()>) -> Self {
        self.task = Some(task);
        self
    }

    /// Cancel the run (Python: `RunResultStreaming.cancel`).
    ///
    /// `Immediate` aborts the background task and drops queued events. `AfterTurn` lets the
    /// current turn finish and stops before the next one; keep consuming events until the stream
    /// ends. Either way the run reports no `final_output` and [`is_cancelled`](Self::is_cancelled)
    /// becomes true. Cancelling a finished run has no effect.
    ///
    /// An `Immediate` cancel tears the background task down from outside it, so there is no
    /// [`RunResult`] to hand back: the terminal event carries [`RunFailure`] with
    /// [`ErrorKind::Cancelled`] instead (Rust-only; Python has no immediate-cancel case to
    /// classify). `AfterTurn` lets the task finish normally and still produces a real
    /// [`RunResult`] with [`RunStatus::Cancelled`].
    pub fn cancel(&mut self, mode: CancelMode) {
        let mut snap = self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if snap.is_complete {
            return;
        }
        match mode {
            CancelMode::AfterTurn => snap.cancel_after_turn = true,
            CancelMode::Immediate => {
                snap.is_cancelled = true;
                snap.is_complete = true;
                snap.final_output = None;
                let failure = snap.to_failure(ErrorKind::Cancelled, "the run was cancelled");
                self.pending_terminal = Some(Err(failure));
                drop(snap);
                // Aborting the task below drops everything it holds, but a tool that handed work
                // to another task, or a nested run, learns of the cancel from the token.
                if let Some(token) = &self.cancellation {
                    token.cancel();
                }
                if let Some(task) = &self.task {
                    task.abort();
                }
                self.rx.close();
                while self.rx.try_recv().is_ok() {}
            }
        }
    }

    /// Whether the run was cancelled before producing a final output.
    pub fn is_cancelled(&self) -> bool {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_cancelled
    }

    /// Whether the agent has finished running.
    pub fn is_complete(&self) -> bool {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_complete
    }

    /// Current agent name.
    pub fn current_agent_name(&self) -> String {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current_agent_name
            .clone()
    }

    /// Final output once available.
    pub fn final_output(&self) -> Option<Value> {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .final_output
            .clone()
    }

    /// Whether the run paused with tool calls waiting for a resolution.
    ///
    /// Drain the stream (or wait until [`Self::is_complete`]) before relying on this; the
    /// background task writes interruptions only after the loop returns.
    pub fn is_interrupted(&self) -> bool {
        !self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .interruptions
            .is_empty()
    }

    /// Convert an interrupted streamed run into a resumable [`RunState`].
    ///
    /// Drain the stream first so the background task has stored the paused state.
    pub fn to_state(&self) -> Result<RunState, AgentsError> {
        let snap = self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        snap.paused_state.clone().ok_or_else(|| {
            AgentsError::User(crate::error::UserError::new(
                "RunResultStreaming.to_state() requires a paused run with interruptions",
            ))
        })
    }

    /// Receive the next stream event.
    ///
    /// Returns `None` when the stream is exhausted. Errors from the run loop are returned as
    /// `Err` on the event that failed (and may also be stored on the snapshot). The last event of a
    /// run is [`StreamEvent::RunCompleted`].
    pub async fn next_event(&mut self) -> Option<Result<StreamEvent, AgentsError>> {
        match self.rx.recv().await {
            Some(event) => Some(event),
            None => self
                .pending_terminal
                .take()
                .map(|outcome| Ok(StreamEvent::RunCompleted(Box::new(outcome)))),
        }
    }

    /// Collect all remaining events into a vector (convenience for tests).
    pub async fn collect_events(&mut self) -> Result<Vec<StreamEvent>, AgentsError> {
        let mut out = Vec::new();
        while let Some(ev) = self.next_event().await {
            out.push(ev?);
        }
        let snap = self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(err) = &snap.error {
            if !snap.is_complete {
                return Err(AgentsError::internal(err.clone()));
            }
        }
        Ok(out)
    }
}

impl Drop for RunResultStreaming {
    fn drop(&mut self) {
        if self.cancel_on_drop {
            self.cancel(CancelMode::Immediate);
        }
    }
}
