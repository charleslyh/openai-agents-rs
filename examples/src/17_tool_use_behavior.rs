//! Deciding what happens after a tool runs: `ToolUseBehavior`
//!
//! By default a tool result goes back to the model, which decides when to stop by writing the
//! answer: one extra model call per tool turn. That is wasteful when the tool's result *is* the
//! answer. `ToolUseBehavior` (set on the agent) decides whether a tool result ends the run:
//! `RunLlmAgain` (default), `StopOnFirstTool`, `StopAtTools { .. }` (end on specific tools) or
//! `Custom(..)` (a function over the turn's results). To constrain what the model may call
//! instead, see `tool_choice`.
//!
//! Each case prints every model call: the tools it was offered, what the model asked for, what
//! the tool returned and what the model wrote, so the effect of the setting is visible call by call.
//!
//! Observe: Every case prints the model calls in order. Judge by the number of calls and by how the
//!   run ended: the default makes two calls and ends with text the model wrote; the stopping cases
//!   make one call and end with the tool result (or the custom value), with no closing text from
//!   the model.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_use_behavior
//! ```

mod common;

use common::model_calls::{agent, report, LOOKUP_FIRST};

use std::sync::Arc;

use opai_agents::{function_tool, RunOptions, ToolUseBehavior, ToolsToFinalOutputResult};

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

/// Baseline for the cases below: the default behavior. The tool result goes back to the model and
/// the model decides when to stop, by writing the answer: two model calls, and the answer is text
/// the model wrote.
async fn stop_by_model() -> ExampleResult {
    report(
        "RunLlmAgain (default): the model decides when to stop",
        agent(LOOKUP_FIRST, vec![lookup()])?,
        RunOptions::new(),
        "run failed",
    )
    .await;
    Ok(())
}

/// The tool's result is the answer, so one model call is enough: the run ends right after the
/// tool, and the model never gets to write a reply.
///
/// That also means no assistant message exists: `new_items` holds only the call and its output.
/// Read the answer from `final_output`, or from `RunEnd::Completed` in a streamed run's last
/// event (example `fire_and_forget`); do not look for a Message item.
async fn stop_on_first_tool() -> ExampleResult {
    let (agent, trace) = agent(LOOKUP_FIRST, vec![lookup()])?;
    let agent = agent.tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    report(
        "StopOnFirstTool: the tool's result is the answer",
        (agent, trace),
        RunOptions::new(),
        "run failed",
    )
    .await;
    Ok(())
}

/// Only the named tool ends the run. `lookup` is an ordinary step whose result goes back to the
/// model; calling `submit_answer` is the signal that the work is done, and its result is the answer.
async fn stop_at_tools() -> ExampleResult {
    let (agent, trace) = agent(
        "Call lookup, then call submit_answer with the status to finish.",
        vec![lookup(), submit_answer()],
    )?;
    let agent = agent.tool_use_behavior(ToolUseBehavior::StopAtTools {
        names: vec!["submit_answer".into()],
    });
    report(
        "StopAtTools [submit_answer]: `lookup` goes back to the model, `submit_answer` ends the run",
        (agent, trace),
        RunOptions::new(),
        "run failed",
    )
    .await;
    Ok(())
}

/// The decision depends on what the tools returned. `Custom` sees every tool result of the turn
/// and returns either a final output (stop) or `run_llm_again` (go back to the model); the final
/// output here is a value built from the result, not the raw tool output.
async fn stop_by_custom() -> ExampleResult {
    let (agent, trace) = agent(LOOKUP_FIRST, vec![lookup()])?;
    let stop_when_shipped = ToolUseBehavior::Custom(Arc::new(|_ctx, results| {
        match results.iter().find(|r| r.output == "shipped") {
            Some(r) => ToolsToFinalOutputResult::final_output(serde_json::json!({
                "tool": r.tool_name,
                "status": r.output,
            })),
            None => ToolsToFinalOutputResult::run_llm_again(),
        }
    }));
    let agent = agent.tool_use_behavior(stop_when_shipped);

    report(
        "Custom: your function decides when to stop, here on a `shipped` result",
        (agent, trace),
        RunOptions::new(),
        "run failed",
    )
    .await;

    Ok(())
}

#[tokio::main]
async fn main() -> ExampleResult {
    stop_by_model().await?;
    stop_on_first_tool().await?;
    stop_at_tools().await?;
    stop_by_custom().await?;
    Ok(())
}
