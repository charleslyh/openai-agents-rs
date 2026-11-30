//! Constraining what the model may call: `ToolChoice`
//!
//! `ToolChoice` (in `ModelSettings`) is sent to the provider with each model call: `Auto`,
//! `Required` (some tool), `None`, or `Function(name)` (one specific tool). A forced choice would
//! otherwise be sent again every turn and the model could never answer, so by default it is reset
//! after the first tool turn (`reset_tool_choice`). To decide whether a tool result ends the run
//! instead, see `tool_use_behavior`.
//!
//! Each case prints every model call: the tools it was offered, what the model asked for, what
//! the tool returned and what the model wrote, so the effect of the setting is visible call by call.
//!
//! Observe: Every case prints the model calls in order. With `Function("lookup")` the first call
//!   must be `lookup` although two tools are offered. With `Required` and reset the second call is
//!   free and the model answers; without reset the model keeps calling tools until `max_turns`
//!   stops the run with an error.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_choice
//! ```

mod common;

use common::model_calls::{agent, report, LOOKUP_FIRST};

use opai_agents::{function_tool, ModelSettings, RunOptions, ToolChoice};

/// Look up the order status.
#[function_tool]
async fn lookup() -> String {
    "shipped".to_string()
}

/// Submit the final answer.
#[function_tool]
async fn submit_answer() -> String {
    "42".to_string()
}

type ExampleResult = Result<(), Box<dyn std::error::Error>>;

fn forcing(choice: ToolChoice) -> ModelSettings {
    ModelSettings {
        tool_choice: Some(choice),
        ..Default::default()
    }
}

/// Pin one tool. Two tools are offered, yet the first call must be `lookup`; the choice is then
/// reset (the default), so the second call is free and the model answers.
async fn function_choice() -> ExampleResult {
    let (agent, trace) = agent(
        "Find the order status with lookup, then answer. Do not call submit_answer.",
        vec![lookup(), submit_answer()],
    )?;
    report(
        "tool_choice Function(\"lookup\"): this tool, first",
        (
            agent.model_settings(forcing(ToolChoice::Function("lookup".into()))),
            trace,
        ),
        RunOptions::new(),
        "run failed",
    )
    .await;
    Ok(())
}

/// The model must call some tool, whichever it picks, and `reset_tool_choice` decides whether that
/// stays in force.
///
/// * `true` (the default): it is dropped after the first tool turn, so the second call is free and
///   the model answers.
/// * `false`: it stays, so the model must call a tool every turn and only `max_turns` stops it.
async fn required_choice(reset: bool) -> ExampleResult {
    let (agent, trace) = agent(LOOKUP_FIRST, vec![lookup()])?;
    let mut agent = agent.model_settings(forcing(ToolChoice::Required));
    agent.reset_tool_choice = reset;
    report(
        &format!("tool_choice Required, reset_tool_choice = {reset}"),
        (agent, trace),
        // A tool the model must call never lets the model answer, so cap the turns instead of
        // looping.
        RunOptions::new().max_turns(3),
        "run stopped",
    )
    .await;
    Ok(())
}

#[tokio::main]
async fn main() -> ExampleResult {
    function_choice().await?;
    required_choice(true).await?;
    required_choice(false).await?;
    Ok(())
}
