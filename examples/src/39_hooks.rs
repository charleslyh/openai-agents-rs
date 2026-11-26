//! Lifecycle hooks
//!
//! Shows how to observe a run without changing it (logging, metrics, progress display):
//! * `RunHooks`, set per run on `RunOptions`, sees every agent in the run.
//! * `AgentHooks`, set on one agent, fires only while that agent is active.
//! * Every method has a no-op default, so implement only what you need.
//!
//! Observe: Note lines in order: `run agent_start`, `run llm_start` (once per model call, so more
//!   than once when tools are used), `run agent_end` with the output, then `agent on_end`. The
//!   `agent` lines come from `AgentHooks`, the `run` lines from `RunHooks`.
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
    Agent, AgentHooks, FunctionTool, ModelSettings, RunContextWrapper, RunHooks, RunOptions, Runner,
};

// Observers only: nothing returned from a hook changes the run.
struct PrintRunHooks;

#[async_trait::async_trait]
impl RunHooks for PrintRunHooks {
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
        .hooks(Arc::new(PrintAgentHooks));

    // Per run, so each call can carry its own (for example a request id).
    let options = RunOptions::new().hooks(Arc::new(PrintRunHooks));

    let input = "Say hello.";
    print::user(input);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
