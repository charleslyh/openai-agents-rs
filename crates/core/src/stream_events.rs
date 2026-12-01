//! Streaming events (Python: `agents.stream_events`).

use serde_json::Value;

use crate::items::RunItem;
use crate::result::{RunFailure, RunResult};

/// Semantic stream event names for [`StreamEvent::RunItem`] (Python: `RunItemStreamEvent.name`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RunItemStreamName {
    /// Assistant message created.
    MessageOutputCreated,
    /// Function/tool call requested.
    ToolCalled,
    /// Tool output produced.
    ToolOutput,
    /// Handoff tool call requested.
    HandoffRequested,
    /// Handoff completed (Python spelling: `handoff_occured`).
    HandoffOccured,
    /// Reasoning output created (Python: `reasoning_item_created`).
    ReasoningItemCreated,
}

impl RunItemStreamName {
    /// Python wire / public name string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MessageOutputCreated => "message_output_created",
            Self::ToolCalled => "tool_called",
            Self::ToolOutput => "tool_output",
            Self::HandoffRequested => "handoff_requested",
            Self::HandoffOccured => "handoff_occured",
            Self::ReasoningItemCreated => "reasoning_item_created",
        }
    }
}

/// A streaming event from an agent run (Python: `StreamEvent`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamEvent {
    /// One Responses API wire event (Python: `RawResponsesStreamEvent.data`).
    ///
    /// The Responses adapter forwards provider events verbatim; Chat Completions and
    /// `ScriptedModel` synthesize the same vocabulary (D-011):
    /// `response.created` → `response.output_item.added` → `response.content_part.added` →
    /// `response.output_text.delta` (visible tokens) and `response.reasoning_summary_text.delta`
    /// / `response.reasoning_text.delta` (thinking) → `response.content_part.done` /
    /// `response.output_item.done` → `response.completed`.
    ///
    /// Every event carries a monotonic `sequence_number` starting at 0, and the terminal
    /// `response.completed` holds the full `response` object.
    RawResponse {
        /// Payload data.
        data: Value,
    },
    /// A run item was created.
    RunItem {
        /// Event name.
        name: RunItemStreamName,
        /// The item.
        item: RunItem,
    },
    /// The active agent changed (or the run started).
    AgentUpdated {
        /// New agent name.
        agent_name: String,
    },
    /// The run is over: always the last event of a streamed run (Rust-only, X-027).
    ///
    /// A consumer that only reads the event stream, such as an SSE bridge that spawned the run and
    /// does not hold the [`RunResultStreaming`](crate::RunResultStreaming), learns here how the run
    /// ended, what the answer was and what it cost: `Ok(RunResult)` for a run that produced one
    /// (completed, interrupted or cooperatively cancelled — see
    /// [`RunResult::status`](crate::RunResult::status)), `Err(RunFailure)` for one that could not
    /// (the background task failed, or [`CancelMode::Immediate`](crate::CancelMode::Immediate) tore
    /// it down from outside). It is sent after the last `Err` of a failed run. A run cancelled with
    /// `CancelMode::Immediate` gets the event from
    /// [`RunResultStreaming::next_event`](crate::RunResultStreaming::next_event) itself, since
    /// the run's task is gone. A nested agent-tool run has its own: it reaches the tool's stream
    /// handler tagged with the tool call, and is never an event of the outer stream.
    RunCompleted(Box<Result<RunResult, RunFailure>>),
}
