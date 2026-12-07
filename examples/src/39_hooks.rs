//! Lifecycle hooks
//!
//! Shows how to observe a run without changing it (logging, metrics, progress display). Pick the
//! scope that matches what you are watching: a dashboard tracking one multi-agent run end-to-end
//! needs the run-wide view, while metrics scoped to a single agent (e.g. one team member's
//! latency) should not have to filter another agent's events out.
//! * `RunHooks`, set per run on `RunOptions`, sees every agent in the run.
//! * `AgentHooks`, set on one agent, fires only while that agent is active.
//! * Every method has a no-op default, so implement only what you need.
//!
//! The run-level events `on_run_start` and `on_run_end` are the two hooks cannot be replaced by
//! the per-agent ones: `on_run_start` fires once, before input guardrails and before any model
//! call, with the input as it was given; `on_run_end` fires once with the `RunResult` or the error
//! that ended the run. Both are Rust-only (X-029).
//!
//! Observe: Note lines in order: `run_start` with the input, `run agent_start`, `run llm_start`
//!   (once per model call, so more than once when tools are used), `run agent_end` with the output,
//!   `agent on_end`, then `run_end ok` with the final output. The `agent` lines come from
//!   `AgentHooks`, the rest from `RunHooks`.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example hooks
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{
    Agent, AgentHooks, AgentsError, FunctionTool, InputLike, ModelSettings, RunContextWrapper,
    RunHooks, RunOptions, RunResult, Runner,
};

// Observers only: nothing returned from a hook changes the run.
struct PrintRunHooks;

#[async_trait::async_trait]
impl RunHooks for PrintRunHooks {
    // Once per run, before input guardrails and any model call.
    async fn on_run_start(&self, agent: &Agent, input: &InputLike) {
        let text = match input {
            InputLike::Text(text) => text.clone(),
            InputLike::Items(items) => format!("{} input items", items.len()),
        };
        print::note(&format!("run_start {} <- {text}", agent.name));
    }

    async fn on_agent_start(&self, _context: RunContextWrapper, agent: &Agent) {
        print::note(&format!("run agent_start {}", agent.name));
    }

    // Fires once per model call, so more than once when tools are involved.
    async fn on_llm_start(
        &self,
        _context: RunContextWrapper,
        agent: &Agent,
        _system_prompt: Option<&str>,
        _input: &[serde_json::Value],
        _model_settings: &ModelSettings,
        _tools: &[FunctionTool],
    ) {
        print::note(&format!("run llm_start {}", agent.name));
    }

    async fn on_agent_end(
        &self,
        _context: RunContextWrapper,
        agent: &Agent,
        output: &serde_json::Value,
    ) {
        print::note(&format!("run agent_end {} -> {output}", agent.name));
    }

    // Once per run, with the result or the error that ended it (a guardrail tripwire included).
    async fn on_run_end(&self, agent: &Agent, outcome: &Result<RunResult, AgentsError>) {
        let line = match outcome {
            Ok(result) => format!("run_end ok {} -> {}", agent.name, result.final_output),
            Err(error) => format!("run_end failed {} -> {error}", agent.name),
        };
        print::note(&line);
    }
}

// The same idea scoped to one agent.
struct PrintAgentHooks;

#[async_trait::async_trait]
impl AgentHooks for PrintAgentHooks {
    async fn on_end(
        &self,
        _context: RunContextWrapper,
        agent: &Agent,
        _output: &serde_json::Value,
    ) {
        print::note(&format!("agent on_end {}", agent.name));
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .hooks(Arc::new(PrintAgentHooks));

    // Per run, so each call can carry its own (for example a request id).
    let options = RunOptions::new().hooks(Arc::new(PrintRunHooks));

    let input = "Say hello.";
    print::user(input);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
