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
//! Each case prints how many model calls it took, which is the visible effect of the setting.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_use_behavior
//! ```

mod common;

use common::print;
use common::spy::Spy;

use std::sync::Arc;

use opai_agents::{
    function_tool, Agent, Model, ModelSettings, RunOptions, Runner, ToolChoice, ToolUseBehavior,
    ToolsToFinalOutputResult,
};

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
fn agent(instructions: &str) -> Result<(Agent, Arc<Spy>), Box<dyn std::error::Error>> {
    let spy = Spy::new(common::model()?);
    let agent = Agent::new("Assistant")
        .instructions(instructions)
        .model(Arc::clone(&spy) as Arc<dyn Model>)
        .tools(vec![lookup(), submit_answer()]);
    Ok((agent, spy))
}

async fn report(title: &str, agent: &Agent, spy: &Spy) {
    let outcome = Runner::run(agent, "Where is my order?", RunOptions::new()).await;
    let mut lines = vec![format!("model calls : {}", spy.calls().len())];
    match outcome {
        Ok(result) => lines.push(format!("final output: {}", result.final_output)),
        Err(error) => lines.push(format!("run failed  : {error}")),
    }
    print::tag_block(title, &lines.join("\n"));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lookup_first = "Call lookup once to find the order status, then answer.";

    print::tag("section", "ToolUseBehavior");

    let (a, spy) = agent(lookup_first)?;
    report(
        "RunLlmAgain (default): the model writes the answer",
        &a,
        &spy,
    )
    .await;

    let (a, spy) = agent(lookup_first)?;
    // `tool_use_behavior` is a property of the agent: it decides what the runner does with a
    // tool result before asking the model again.
    let a = a.tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    report("StopOnFirstTool: the tool's result is the answer", &a, &spy).await;

    let (a, spy) = agent("Call lookup, then call submit_answer to finish.")?;
    let a = a.tool_use_behavior(ToolUseBehavior::StopAtTools {
        stop_at_tool_names: vec!["submit_answer".into()],
    });
    report(
        "StopAtTools [submit_answer]: `lookup` goes back to the model, `submit_answer` ends the run",
        &a,
        &spy,
    )
    .await;

    let (a, spy) = agent(lookup_first)?;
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
    let forced = ModelSettings {
        tool_choice: Some(ToolChoice::Function("lookup".into())),
        ..Default::default()
    };

    for reset in [true, false] {
        let (mut a, spy) = agent(lookup_first)?;
        a = a.model_settings(forced.clone());
        a.reset_tool_choice = reset;
        // A forced tool never lets the model answer, so cap the turns instead of looping.
        let outcome = Runner::run(&a, "Where is my order?", RunOptions::new().max_turns(3)).await;
        let mut lines: Vec<String> = spy
            .calls()
            .iter()
            .enumerate()
            .map(|(i, call)| {
                format!(
                    "call {}: tool_choice = {:?}",
                    i + 1,
                    call.settings.tool_choice
                )
            })
            .collect();
        if let Err(error) = outcome {
            lines.push(format!("run failed: {error}"));
        }
        print::tag_block(
            &format!("forced `lookup`, reset_tool_choice = {reset}"),
            &lines.join("\n"),
        );
    }
    Ok(())
}
