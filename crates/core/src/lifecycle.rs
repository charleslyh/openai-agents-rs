//! Lifecycle hooks (Python: `agents.lifecycle`).
//!
//! Every method has a no-op default, so implement only the events you care about.

use async_trait::async_trait;
use serde_json::Value;

use crate::agent::Agent;
use crate::error::{AgentsError, ModelError};
use crate::items::{InputLike, ModelResponse, ResponseInputItem};
use crate::model_settings::ModelSettings;
use crate::result::RunResult;
use crate::run_context::RunContextWrapper;
use crate::tool::{FunctionTool, ToolContext};

/// What one LLM attempt was given (Rust-only, X-030), for
/// [`RunHooks::on_llm_attempt`].
#[derive(Debug)]
pub struct LlmAttempt<'a> {
    /// 1 for the first attempt of a turn, 2 for its first retry, and so on.
    pub attempt: u32,
    /// The system prompt of the call, after instruction resolution and model middleware.
    pub system_prompt: Option<&'a str>,
    /// The conversation as the model received it.
    pub input_items: &'a [ResponseInputItem],
    /// The settings resolved for this turn.
    pub model_settings: &'a ModelSettings,
    /// The tools offered for this turn.
    pub tools: &'a [FunctionTool],
}

/// Hooks invoked during a run (Python: `agents.lifecycle.RunHooks`).
///
/// Rust adds two run-boundary events (X-029), so one [`RunOptions::hooks`](crate::run::RunOptions::hooks)
/// registration sees the whole run as well as the agent, tool and model events inside it. Both
/// hook traits also receive the resolved [`ModelSettings`] and offered [`FunctionTool`] list on
/// `on_llm_start`, taken from the same turn setup that later builds `ModelRequest`.
#[async_trait]
pub trait RunHooks: Send + Sync {
    /// Called once for a fresh run, before input guardrails and before any model call. Resuming a
    /// paused run does not call it again: that run has already started.
    async fn on_run_start(&self, _agent: &Agent, _input: &InputLike) {}

    /// Called before an agent is invoked; also called again after each handoff.
    async fn on_agent_start(&self, _context: RunContextWrapper, _agent: &Agent) {}

    /// Called when an agent produced its final output.
    async fn on_agent_end(&self, _context: RunContextWrapper, _agent: &Agent, _output: &Value) {}

    /// Called once when the run loop ends, with its result or the error that ended it (an input
    /// guardrail tripwire included). A resumed run reports its own end; a paused run is an `Ok`
    /// whose [`RunResult::is_interrupted()`] is true.
    async fn on_run_end(&self, _agent: &Agent, _outcome: &Result<RunResult, AgentsError>) {}

    /// Called when a handoff occurs.
    async fn on_handoff(
        &self,
        _context: RunContextWrapper,
        _from_agent: &Agent,
        _to_agent: &Agent,
    ) {
    }

    /// Called immediately before a tool is invoked.
    async fn on_tool_start(&self, _context: ToolContext, _agent: &Agent, _tool: &FunctionTool) {}

    /// Called immediately after a tool returns.
    async fn on_tool_end(
        &self,
        _context: ToolContext,
        _agent: &Agent,
        _tool: &FunctionTool,
        _result: &Value,
    ) {
    }

    /// Called immediately before the agent issues an LLM call.
    ///
    /// `model_settings` and `tools` are the resolved values for this turn: after agent settings,
    /// run-config overrides, tool-choice reset and enabled-tool resolution.
    async fn on_llm_start(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _system_prompt: Option<&str>,
        _input_items: &[ResponseInputItem],
        _model_settings: &ModelSettings,
        _tools: &[FunctionTool],
    ) {
    }

    /// Called immediately after the agent receives an LLM response.
    async fn on_llm_end(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _response: &ModelResponse,
    ) {
    }

    /// Called after every attempt of an LLM call, success or failure (Rust-only, X-030).
    ///
    /// `on_llm_start` fires once per turn, before the first attempt; a call with
    /// `ModelSettings::retry` set, or one retried for provider-side reasons, makes more than one
    /// attempt, and `on_llm_end` only ever sees the attempt that succeeded. This fires once per
    /// attempt, in order, with the request it was given and its own outcome, so a count of calls
    /// (`attempt == 1` is the first) and failed attempts can both be reconstructed. Not fired for
    /// [`AgentHooks`], since retries are a run-wide (`RunOptions`) concern.
    async fn on_llm_attempt(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _attempt: &LlmAttempt<'_>,
        _outcome: Result<&ModelResponse, &ModelError>,
    ) {
    }
}

/// Hooks scoped to a single agent (Python: `AgentHooks`).
#[async_trait]
pub trait AgentHooks: Send + Sync {
    /// Called before this agent is invoked.
    async fn on_start(&self, _context: RunContextWrapper, _agent: &Agent) {}

    /// Called when this agent produced its final output.
    async fn on_end(&self, _context: RunContextWrapper, _agent: &Agent, _output: &Value) {}

    /// Called when this agent is being handed off to.
    async fn on_handoff(&self, _context: RunContextWrapper, _agent: &Agent, _source: &Agent) {}

    /// Called immediately before a tool is invoked.
    async fn on_tool_start(&self, _context: ToolContext, _agent: &Agent, _tool: &FunctionTool) {}

    /// Called immediately after a tool returns.
    async fn on_tool_end(
        &self,
        _context: ToolContext,
        _agent: &Agent,
        _tool: &FunctionTool,
        _result: &Value,
    ) {
    }

    /// Called immediately before this agent issues an LLM call, with the resolved settings and
    /// offered tools of the turn.
    async fn on_llm_start(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _system_prompt: Option<&str>,
        _input_items: &[ResponseInputItem],
        _model_settings: &ModelSettings,
        _tools: &[FunctionTool],
    ) {
    }

    /// Called immediately after this agent receives an LLM response.
    async fn on_llm_end(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _response: &ModelResponse,
    ) {
    }
}
