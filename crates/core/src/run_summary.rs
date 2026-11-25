//! How a run ended: the facts shared by [`RunResult::summary`](crate::RunResult::summary) and the
//! terminal stream event [`StreamEvent::RunCompleted`](crate::StreamEvent::RunCompleted).

use serde_json::Value;

use crate::error::AgentsError;
use crate::items::ToolInterruptionItem;
use crate::usage::Usage;

/// How a run ended and what it cost: one structure for a finished [`RunResult`](crate::RunResult)
/// ([`RunResult::summary`](crate::RunResult::summary)) and for a streamed run, where it is the
/// payload of [`StreamEvent::RunCompleted`](crate::StreamEvent::RunCompleted).
///
/// Whether and how to show the answer is the caller's call. The per-request usage entries stay on
/// the result or the snapshot of the streaming handle.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunSummary {
    /// How the run ended, with what belongs to that ending.
    pub end: RunEnd,
    /// Usage aggregated over every model call of the run.
    pub usage: Usage,
    /// Name of the agent that was running at the end (after a handoff, not the starting agent).
    pub last_agent_name: String,
    /// Turns the run took.
    pub turns: usize,
    /// Id of the last model response, when the provider sent one.
    pub last_response_id: Option<String>,
}

/// How a run ended.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RunEnd {
    /// The run produced a final output.
    Completed(FinalOutput),
    /// The run paused for tool approvals; resume it from `RunResultStreaming::to_state`.
    #[non_exhaustive]
    Interrupted {
        /// The tool calls waiting for approval.
        interruptions: Vec<ToolInterruptionItem>,
    },
    /// The run was cancelled before it produced a final output.
    Cancelled,
    /// The run ended with an error. A returned run never has this ending (its error is the `Err`);
    /// a streamed run sends the error before the terminal event.
    Failed(RunFailure),
}

impl RunEnd {
    /// Wire name: `completed`, `interrupted`, `cancelled` or `failed`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Completed(_) => "completed",
            Self::Interrupted { .. } => "interrupted",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
        }
    }
}

/// The final output of a run that completed.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FinalOutput {
    /// The value `RunResult::final_output` has: after output guardrails and transforms.
    pub value: Value,
    /// Where the answer came from.
    pub origin: OutputOrigin,
    /// The output guardrail whose transform replaced the output, when one did. The messages that
    /// were streamed keep the text the model wrote, so they differ from [`Self::value`] then.
    pub rewritten_by: Option<String>,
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

/// Why a run failed.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunFailure {
    /// The class of the error.
    pub kind: ErrorKind,
    /// The error's message.
    pub message: String,
}

/// The class of a run's error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The turn limit was exceeded.
    MaxTurns,
    /// An input, output or tool guardrail halted the run.
    Guardrail,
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

impl RunFailure {
    pub(crate) fn from_error(error: &AgentsError) -> Self {
        Self {
            kind: ErrorKind::from(error),
            message: error.to_string(),
        }
    }
}
