//! Human-in-the-loop approvals
//!
//! By default the run asks for each paused call through `RunOptions::resolve_with` and carries
//! on by itself. `HITL_MODE=persist` shows the explicit flow instead: the paused run is saved as
//! JSON, loaded back, resolved and resumed, which is what a run that outlives the process needs.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//! Non-interactive: `HITL_AUTO=approve` or `HITL_AUTO=reject`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example hitl
//! HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl
//! HITL_MODE=persist HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl
//! ```

mod common;

use std::path::Path;

use opai_agents::prelude::*;

/// Get the weather for a given city.
// No approval needed: this tool runs freely. Only `get_temperature` below can pause the run.
#[function_tool]
async fn get_weather(city: String) -> String {
    format!("The weather in {city} is sunny")
}

/// `FunctionTool::typed` generates the schema and parses the arguments from `#[derive]`s.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct City {
    /// The city to look up.
    city: String,
}

fn get_temperature_tool() -> FunctionTool {
    FunctionTool::typed(
        "get_temperature",
        "Get the temperature for a given city",
        |_ctx, City { city }| async move {
            Ok(serde_json::Value::String(format!(
                "The temperature in {city} is 20° Celsius"
            )))
        },
    )
    // Approval can depend on the call: return true to pause for a human, false to run at once.
    .with_needs_resolution_fn(|params, _call_id| async move {
        // Dynamic approval: only Oakland (matches Python example). The predicate sees the raw
        // arguments, as it does before the call is made.
        params
            .get("city")
            .and_then(|c| c.as_str())
            .map(|c| c.contains("Oakland"))
            .unwrap_or(false)
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Weather Assistant")
        .instructions(
            "You are a helpful weather assistant. \
             Answer questions about weather and temperature using the available tools.",
        )
        .model(common::model()?)
        .tools(vec![get_weather(), get_temperature_tool()]);

    let input = "What is the weather and temperature in Oakland?";
    common::fmt::print_user(input);

    // Two ways to handle the same pause. The default answers inside the run with a callback.
    // `HITL_MODE=persist` stops the run, saves it to a file and resumes it, which is the shape of
    // a real approval flow.
    let result = if std::env::var("HITL_MODE").as_deref() == Ok("persist") {
        run_with_saved_state(&agent, input).await?
    } else {
        // `resolve_with` is called for every call that needs approval, and its answer decides
        // the call: `Run` executes it, `reject(..)` skips it and tells the model why.
        let options = RunOptions::new().resolve_with(|call| async move {
            common::fmt::print_tool_request(&call.tool_name, None, &call.arguments);
            match common::confirm("Do you approve this tool call?") {
                Ok(true) => ToolResolution::Run,
                _ => ToolResolution::reject("The user rejected this tool call."),
            }
        });
        Runner::run(&agent, input, options).await?
    };

    common::fmt::print_final_output(
        "Weather Assistant",
        result.final_output_as_str().unwrap_or_default(),
    );
    Ok(())
}

/// The explicit flow: save the paused run, load it back, resolve each call, resume.
async fn run_with_saved_state(
    agent: &Agent,
    input: &str,
) -> Result<RunResult, Box<dyn std::error::Error>> {
    let mut result = Runner::run(agent, input, RunOptions::new()).await?;
    let path = Path::new(".cache/agent_patterns/human_in_the_loop/result.json");

    while result.is_interrupted() {
        common::fmt::print_note("run interrupted - tool approval required");

        // `to_state` captures the paused run. It is plain data, so it can be written to disk.
        let mut state = result.to_state()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&state.to_json())?)?;
        common::fmt::print_note(&format!("state saved to {}", path.display()));

        common::fmt::print_note(&format!("loading state from {}", path.display()));
        let stored: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        // Rebuilding the state needs the agent, because the state refers to it by name and the
        // agent's tools and model are not stored.
        state = RunState::from_json(&agent.name, stored)?;

        for interruption in result.interruptions.clone() {
            common::fmt::print_tool_request(
                &interruption.tool_name,
                Some(&interruption.call_id),
                &interruption.arguments,
            );
            if common::confirm("\nDo you approve this tool call?")? {
                common::fmt::print_note(&format!("approved: {}", interruption.tool_name));
                state.approve(&interruption, false);
            } else {
                common::fmt::print_note(&format!("rejected: {}", interruption.tool_name));
                state.reject(&interruption, false, None);
            }
        }

        common::fmt::print_note("resuming agent execution");
        result = Runner::run_state(agent, state, RunOptions::new()).await?;
    }
    Ok(result)
}
