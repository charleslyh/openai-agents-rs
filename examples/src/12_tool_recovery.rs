//! Tool failure recovery
//!
//! Shows that a failing tool does not end the run: `flaky_inventory` fails on its first call, the
//! error message goes back to the model as the tool result, and the model can retry. Retrying is
//! the model's decision, not the runner's.
//!
//! Observe: Two `flaky_inventory` calls: the first output is the failure message, the second is `42
//!   units in stock`, and the final answer reports 42. A single failed call followed by an apology
//!   means the model chose not to retry.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_recovery
//! ```

mod common;

use common::print;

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

    // `typed` derives the schema from `Item`; the `FunctionTool` here is built by hand because
    // the closure needs shared state (`calls`).
    FunctionTool::typed(
        "flaky_inventory",
        "Check warehouse inventory for an item (may fail transiently)",
        move |_ctx, Item { item }| {
            let calls = Arc::clone(&calls);
            async move {
                let n = calls.fetch_add(1, Ordering::SeqCst) + 1;

                // Fail once on purpose so the model has something to recover from.
                if n == 1 {
                    return Err(AgentsError::tool(format!(
                        "inventory backend unavailable for {item}, try again"
                    )));
                }
                Ok(json!("42 units in stock"))
            }
        },
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Ops")
        // No instructions needed: a capable model retries on its own after a transient error.
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![flaky_inventory()]);

    let input = "Check warehouse inventory for widget A.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
