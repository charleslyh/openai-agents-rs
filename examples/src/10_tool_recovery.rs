//! Tool failure recovery
//!
//! Web demo checklist: "Tool failure recovery".
//!
//! `flaky_inventory` fails on its first call. A failing tool does not end the run: the error
//! text goes back to the model, which can read it and call the tool again.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_recovery
//! ```

mod common;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use opai_agents::{Agent, AgentsError, FunctionTool, RunOptions, Runner};
use serde_json::json;

/// The tool's arguments (see [`FunctionTool::typed`]).
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Item {
    /// The item to count.
    item: String,
}

fn flaky_inventory() -> FunctionTool {
    let calls = Arc::new(AtomicU32::new(0));

    // `FunctionTool::typed` derives the schema from the argument type and parses the arguments.
    FunctionTool::typed(
        "flaky_inventory",
        "Check warehouse inventory for an item (may fail transiently)",
        move |_ctx, Item { item }| {
            let calls = Arc::clone(&calls);
            async move {
                let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
                common::fmt::print_tool_request(
                    "flaky_inventory",
                    None,
                    &serde_json::json!({ "item": item }),
                );

                // A tool error does not end the run: the message goes back to the model as the
                // tool result, so it can read the cause and decide to retry or give up.
                if n == 1 {
                    return Err(AgentsError::tool(
                        "inventory backend unavailable, try again",
                    ));
                }
                Ok(json!("42 units in stock"))
            }
        },
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Ops")
        // Recovery is the model's job, so the instructions say how to react to a failure.
        .instructions("Use flaky_inventory. If it fails, read the error and retry the call once.")
        .model(common::model()?)
        .tools(vec![flaky_inventory()]);

    let input = "Check warehouse inventory for widget A.";
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    common::fmt::print_user(input);
    common::fmt::print_final_output("Ops", result.final_output_as_str().unwrap_or_default());
    Ok(())
}
