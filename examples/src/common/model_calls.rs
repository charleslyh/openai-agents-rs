//! Shared by the tool-policy examples: run an agent once and print every model call it made.
//!
//! One block per call shows what the model was offered, what it asked for, what the tool returned
//! and what it wrote, so the effect of a setting is visible call by call.

use std::sync::Arc;

use opai_agents::{Agent, FunctionTool, Model, RunItem, RunOptions, RunResult, Runner};
use serde_json::Value;

use super::print;
use super::spy::{Call, Spy};

pub const QUESTION: &str = "Where is my order?";
pub const LOOKUP_FIRST: &str = "Call lookup once to find the order status, then answer.";

/// An agent with the given tools, and the spy that records its model calls.
pub fn agent(
    instructions: &str,
    tools: Vec<FunctionTool>,
) -> Result<(Agent, Arc<Spy>), Box<dyn std::error::Error>> {
    let spy = Spy::new(super::model()?);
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
pub async fn report(
    title: &str,
    (agent, spy): (Agent, Arc<Spy>),
    options: RunOptions,
    on_error: &str,
) {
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
