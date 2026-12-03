//! Human-in-the-loop approvals
//!
//! Shows how to put a human decision in front of a risky tool call:
//! * `needs_approval` (here dynamic: only some arguments) pauses the run before the tool executes.
//! * The answer comes from resolving [`RunResult::interruptions`] on a [`RunState`] and resuming
//!   with [`Runner::run_state`] — the one supported path for HITL, in-process or across machines.
//!
//! A run can also be parked and resumed outside the process (a saved `RunState`, resumed minutes
//! or days later, possibly on another machine) — that is the dedicated `run_state_store` example.
//! `common::hitl::resolve_until_done` below is only this file's loop extracted to avoid repeating
//! it; it is not part of the SDK.
//!
//! Observe: A pause on the Oakland call asking for approval (or auto-answered by `HITL_AUTO`), then
//!   the answer after approval. Calls for other cities run without a pause. With `reject` the model
//!   explains it was denied.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `HITL_AUTO`
//! (`approve` or `reject`, for non-interactive runs).
//!
//! ```bash
//! cargo run -p opai-agents-examples --example hitl
//! HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl
//! ```

mod common;

use common::print;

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
    .with_needs_resolution(NeedsResolution::dynamic(|params, _call_id| async move {
        // Only Oakland needs a human; the predicate sees the raw arguments before the call is made.
        params
            .get("city")
            .and_then(|c| c.as_str())
            .map(|c| c.contains("Oakland"))
            .unwrap_or(false)
    }))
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

    let options = RunOptions::new();
    let result = Runner::run(&agent, input, options.clone()).await?;

    // `reject(..)` skips the call and tells the model why; `Run` executes it. The loop resolves
    // every pause (the model may ask again after resuming) and stops once the run finishes.
    let result = common::hitl::resolve_until_done(&agent, result, &options, |state, item| {
        print::note(&format!(
            "approval requested: {} {}",
            item.tool_name, item.arguments
        ));
        let resolution = match common::confirm("Do you approve this tool call?") {
            Ok(true) => ToolResolution::Run,
            _ => ToolResolution::reject("The user rejected this tool call."),
        };
        state.resolve(item, resolution);
    })
    .await?;

    print::run_items(&result);
    Ok(())
}
