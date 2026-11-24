//! Tool timeout
//!
//! Web demo checklist: "Tool timeout".
//!
//! `slow_report` outlives its 1 s limit. The timeout becomes a tool result for the model, so
//! the run continues and the agent can tell the user what happened.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_timeout
//! ```

mod common;

use common::print;

use std::time::Duration;

use opai_agents::{Agent, FunctionTool, RunOptions, Runner};
use serde_json::json;

fn slow_report() -> FunctionTool {
    // `()` means no parameters: the SDK advertises an empty object schema and ignores the
    // `{}` (or empty string) a model sends for a parameterless call.
    FunctionTool::typed(
        "slow_report",
        "Build the quarterly report (takes a long time)",
        |_ctx, ()| async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(json!("report ready"))
        },
    )
    // A hanging tool would hang the whole run; the timeout (in seconds) cuts it off and the
    // model receives the timeout message as this call's result.
    .with_timeout(1.0)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Ops")
        .instructions("Use slow_report to build reports. If it times out, say so.")
        .model(common::model()?)
        .tools(vec![slow_report()]);

    let input = "Build the quarterly report.";
    print::user(input);
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
