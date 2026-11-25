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
    function_tool, Agent, FunctionTool, Model, ModelSettings, RunItem, RunOptions, Runner,
    ToolChoice, ToolUseBehavior, ToolsToFinalOutputResult,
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

/// An agent with two tools, and the spy that counts its model calls.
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

/// Run `agent` once and show every model call, with how many there were.
async fn report(title: &str, agent: &Agent, spy: &Spy) {
    let outcome = Runner::run(agent, "Where is my order?", RunOptions::new()).await;
    let calls = spy.calls();
    let (ran, ending) = match &outcome {
        Ok(result) => {
            let ran: Vec<(String, String)> = result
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
                .collect();
            (ran, format!("=> run ended with: {}", result.final_output))
        }
        Err(error) => (Vec::new(), format!("=> run failed: {error}")),
    };
    print::tag_block(title, &trace(&calls, &ran, &ending));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lookup_first = "Call lookup once to find the order status, then answer.";

    print::tag("section", "ToolUseBehavior");

    let (a, spy) = agent(lookup_first, vec![lookup()])?;
    report(
        "RunLlmAgain (default): the model writes the answer",
        &a,
        &spy,
    )
    .await;

    let (a, spy) = agent(lookup_first, vec![lookup()])?;
    // `tool_use_behavior` is a property of the agent: it decides what the runner does with a
    // tool result before asking the model again.
    let a = a.tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    report("StopOnFirstTool: the tool's result is the answer", &a, &spy).await;

    let (a, spy) = agent(
        "Call lookup, then call submit_answer with the status to finish.",
        vec![lookup(), submit_answer()],
    )?;
    let a = a.tool_use_behavior(ToolUseBehavior::StopAtTools {
        stop_at_tool_names: vec!["submit_answer".into()],
    });
    report(
        "StopAtTools [submit_answer]: `lookup` goes back to the model, `submit_answer` ends the run",
        &a,
        &spy,
    )
    .await;

    let (a, spy) = agent(lookup_first, vec![lookup()])?;
    // `Custom` sees every tool result of the turn and returns either a final output (stop) or
    // `run_llm_again` (go back to the model). Use it when only some results should end the run.
    let a = a.tool_use_behavior(ToolUseBehavior::Custom(Arc::new(
        |_ctx, results| match results.iter().find(|r| r.output == "shipped") {
            Some(r) => ToolsToFinalOutputResult::final_output(serde_json::json!({
                "tool": r.tool_name,
                "status": r.output,
            })),
            None => ToolsToFinalOutputResult::run_llm_again(),
        },
    )));
    report(
        "Custom: end only when a result says `shipped`, with an answer you build",
        &a,
        &spy,
    )
    .await;

    print::tag("section", "ToolChoice");

    // `ToolChoice` goes in `ModelSettings` and is sent to the provider with each model call.
    let required = ModelSettings {
        tool_choice: Some(ToolChoice::Required),
        ..Default::default()
    };

    for reset in [true, false] {
        let (mut a, spy) = agent(lookup_first, vec![lookup()])?;
        a = a.model_settings(required.clone());
        a.reset_tool_choice = reset;
        // A tool the model must call never lets the model answer, so cap the turns instead of looping.
        let outcome = Runner::run(&a, "Where is my order?", RunOptions::new().max_turns(3)).await;
        let ending = match &outcome {
            Ok(result) => format!("=> run ended with: {}", result.final_output),
            Err(error) => format!("=> run stopped: {error}"),
        };
        print::tag_block(
            &format!("tool_choice Required, reset_tool_choice = {reset}"),
            &trace(&spy.calls(), &[], &ending),
        );
    }
    Ok(())
}
