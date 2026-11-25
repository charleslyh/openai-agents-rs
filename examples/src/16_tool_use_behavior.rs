//! Deciding what happens after a tool runs, and what the model may call
//!
//! By default a tool result goes back to the model, which writes the answer: one extra model call
//! per tool turn. That is wasteful when the tool's result *is* the answer, and it is not enough
//! when a particular tool must be called. Two settings cover both:
//!
//! * **`ToolUseBehavior`** (on the agent) decides whether a tool result ends the run:
//!   `RunLlmAgain` (default), `StopOnFirstTool`, `StopAtTools { .. }` (end on specific tools) or
//!   `Custom(..)` (a function over the turn's results).
//! * **`ToolChoice`** (in `ModelSettings`) constrains the model's next call: `Auto`, `Required`,
//!   `None`, or `Function(name)` to force one tool. By default it is reset after the first tool
//!   turn (`reset_tool_choice`), because a forced tool would otherwise be called again forever.
//!
//! Each case prints every model call: the tools it was offered, what the model asked for, what
//! the tool returned and what the model wrote, so the effect of the setting is visible call by call.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_use_behavior
//! ```

mod common;

use common::print;
use common::spy::{Call, Spy};

use std::sync::Arc;

use opai_agents::{
    function_tool, Agent, FunctionTool, Model, ModelSettings, RunItem, RunOptions, RunResult,
    Runner, ToolChoice, ToolUseBehavior, ToolsToFinalOutputResult,
};
use serde_json::Value;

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

const QUESTION: &str = "Where is my order?";
const LOOKUP_FIRST: &str = "Call lookup once to find the order status, then answer.";

/// An agent with the given tools, and the spy that records its model calls.
fn agent(
    instructions: &str,
    tools: Vec<FunctionTool>,
) -> Result<(Agent, Arc<Spy>), Box<dyn std::error::Error>> {
    let spy = Spy::new(common::model()?);
    let agent = Agent::new("Assistant")
        .instructions(instructions)
        .model(Arc::clone(&spy) as Arc<dyn Model>)
        .tools(tools);
    Ok((agent, spy))
}

/// The `(call_id, output)` of every tool the run executed.
fn tool_results(result: &RunResult) -> Vec<(String, String)> {
    result
        .new_items
        .iter()
        .filter_map(|item| match item {
            RunItem::ToolCallOutput(out) => Some((
                out.raw_item["call_id"].as_str().unwrap_or("?").to_string(),
                match &out.output {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                },
            )),
            _ => None,
        })
        .collect()
}

/// One block per model call: what it was offered, what the model did, and what came back.
///
/// `ran` are the tool results of the run, for the last call: with a behavior that stops after a
/// tool there is no later call whose input would carry them.
fn trace(calls: &[Call], ran: &[(String, String)], ending: &str) -> String {
    let mut lines = Vec::new();
    for (i, call) in calls.iter().enumerate() {
        lines.push(format!(
            "model call {}: offered [{}], tool_choice {:?}",
            i + 1,
            call.tools.join(", "),
            call.settings.tool_choice
        ));
        for (id, name, arguments) in call.tool_calls() {
            let result = calls
                .iter()
                .flat_map(Call::tool_outputs)
                .chain(ran.iter().cloned())
                .find(|(call_id, _)| *call_id == id)
                .map_or(
                    "(not run: the run ended first)".to_string(),
                    |(_, output)| output,
                );
            lines.push(format!("  model asked  : {name}({arguments})"));
            lines.push(format!("  tool returned: {result}"));
        }
        let text = call.text();
        if !text.is_empty() {
            lines.push(format!("  model wrote  : {text}"));
        }
    }
    lines.push(format!("{ending}  (model calls: {})", calls.len()));
    lines.join("\n")
}

/// Run `agent` once and print every model call, with how many there were. `on_error` words the
/// last line when the run fails.
async fn report(title: &str, (agent, spy): (Agent, Arc<Spy>), options: RunOptions, on_error: &str) {
    let outcome = Runner::run(&agent, QUESTION, options).await;
    let (ran, ending) = match &outcome {
        Ok(result) => (
            tool_results(result),
            format!("=> run ended with: {}", result.final_output),
        ),
        Err(error) => (Vec::new(), format!("=> {on_error}: {error}")),
    };
    print::tag_block(title, &trace(&spy.calls(), &ran, &ending));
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
/// event (example 52); do not look for a Message item.
async fn stop_on_first_tool() -> ExampleResult {
    let (agent, spy) = agent(LOOKUP_FIRST, vec![lookup()])?;
    let agent = agent.tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    report(
        "StopOnFirstTool: the tool's result is the answer",
        (agent, spy),
        RunOptions::new(),
        "run failed",
    )
    .await;
    Ok(())
}

/// Only the named tool ends the run. `lookup` is an ordinary step whose result goes back to the
/// model; calling `submit_answer` is the signal that the work is done, and its result is the answer.
async fn stop_at_tools() -> ExampleResult {
    let (agent, spy) = agent(
        "Call lookup, then call submit_answer with the status to finish.",
        vec![lookup(), submit_answer()],
    )?;
    let agent = agent.tool_use_behavior(ToolUseBehavior::StopAtTools {
        names: vec!["submit_answer".into()],
    });
    report(
        "StopAtTools [submit_answer]: `lookup` goes back to the model, `submit_answer` ends the run",
        (agent, spy),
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
    let (agent, spy) = agent(LOOKUP_FIRST, vec![lookup()])?;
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
        (agent, spy),
        RunOptions::new(),
        "run failed",
    )
    .await;

    Ok(())
}

/// Force the model to call a tool (`ToolChoice::Required`) and show what `reset_tool_choice` does.
/// The choice is sent with every model call.
///
/// * `true` (the default): it is dropped after the first tool turn, so the second call is free and
///   the model answers.
/// * `false`: it stays, so the model must call a tool every turn and only `max_turns` stops it.
async fn required_tool_choice(reset: bool) -> ExampleResult {
    let (agent, spy) = agent(LOOKUP_FIRST, vec![lookup()])?;
    let mut agent = agent.model_settings(ModelSettings {
        tool_choice: Some(ToolChoice::Required),
        ..Default::default()
    });
    agent.reset_tool_choice = reset;
    report(
        &format!("tool_choice Required, reset_tool_choice = {reset}"),
        (agent, spy),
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
    print::tag("section", "ToolUseBehavior");
    stop_by_model().await?;
    stop_on_first_tool().await?;
    stop_at_tools().await?;
    stop_by_custom().await?;

    print::tag("section", "ToolChoice");
    required_tool_choice(true).await?;
    required_tool_choice(false).await?;
    Ok(())
}
