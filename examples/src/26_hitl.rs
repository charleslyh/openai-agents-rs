//! Human-in-the-loop approvals
//!
//! Shows how to put a human decision in front of a risky tool call:
//! * `needs_approval` (here dynamic: only some arguments) pauses the run before the tool executes.
//! * By default the answer comes inside the run, from the `RunOptions::resolve_with` callback.
//! * `HITL_MODE=persist` shows the explicit flow for runs that outlive the process: save the
//!   paused state as JSON, load it back, resolve and resume.
//!
//! Observe: A pause on the Oakland call asking for approval (or auto-answered by `HITL_AUTO`), then
//!   the answer after approval. Calls for other cities run without a pause. With `reject` the model
//!   explains it was denied.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `HITL_AUTO`
//! (`approve` or `reject`, for non-interactive runs), `HITL_MODE`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example hitl
//! HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl
//! HITL_MODE=persist HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl
//! ```

mod common;

use common::print;

use std::path::Path;

use opai_agents::prelude::*;

/// Get the weather for a given city.
// Read-only, so it needs no approval; only `get_temperature` below can pause the run.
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
    // Approval can depend on the call: true pauses for a human, false runs at once.
    .with_needs_resolution_fn(|params, _call_id| async move {
        // Only Oakland needs a human; the predicate sees the raw arguments before the call is made.
        params
            .get("city")
            .and_then(|c| c.as_str())
            .map(|c| c.contains("Oakland"))
            .unwrap_or(false)
    })
}

/// The explicit flow: save the paused run, load it back, resolve each call, resume.
async fn run_with_saved_state(
    agent: &Agent,
    input: &str,
) -> Result<RunResult, Box<dyn std::error::Error>> {
    let mut result = Runner::run(agent, input, RunOptions::new()).await?;
    let path = Path::new(".cache/agent_patterns/human_in_the_loop/result.json");

    while result.is_interrupted() {
        print::note("run interrupted - tool approval required");

        // The state is plain data, so it can be written to disk.
        let mut state = result.to_state()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&state.to_json())?)?;
        print::note(&format!("state saved to {}", path.display()));

        print::note(&format!("loading state from {}", path.display()));
        let stored: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        // The state stores the agent by name only; tools and model are supplied again here.
        state = RunState::from_json(&agent.name, stored)?;

        for interruption in result.interruptions.clone() {
            // The final transcript prints executed calls; this line only marks the approval step.
            print::note(&format!(
                "approval requested: {} {}",
                interruption.tool_name, interruption.arguments
            ));
            if common::confirm("\nDo you approve this tool call?")? {
                print::note(&format!("approved: {}", interruption.tool_name));
                state.approve(&interruption, false);
            } else {
                print::note(&format!("rejected: {}", interruption.tool_name));
                state.reject(&interruption, false, None);
            }
        }

        print::note("resuming agent execution");
        result = Runner::run_state(agent, state, RunOptions::new()).await?;
    }
    Ok(result)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Weather Assistant")
        .instructions(
            "You are a helpful weather assistant. \
             Answer questions about weather and temperature using the available tools.",
        )
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_weather(), get_temperature_tool()]);

    let input = "What is the weather and temperature in Oakland?";
    print::user(input);

    // Two ways to handle the same pause: a callback inside the run, or stop-save-resume, which is
    // the shape of a real approval flow.
    let result = if std::env::var("HITL_MODE").as_deref() == Ok("persist") {
        run_with_saved_state(&agent, input).await?
    } else {
        // `reject(..)` skips the call and tells the model why; `Run` executes it.
        let options = RunOptions::new().resolve_with(|call| async move {
            // Same reason as above: approval is a status line, the executed call is in the transcript.
            print::note(&format!(
                "approval requested: {} {}",
                call.tool_name, call.arguments
            ));
            match common::confirm("Do you approve this tool call?") {
                Ok(true) => ToolResolution::Run,
                _ => ToolResolution::reject("The user rejected this tool call."),
            }
        });
        Runner::run(&agent, input, options).await?
    };

    print::run_items(&result);
    Ok(())
}
