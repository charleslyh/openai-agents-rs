//! Tool timeout
//!
//! Shows how to keep a hanging tool from hanging the run:
//! * `slow_report` would take 30 s but is limited to 1 s.
//! * The timeout becomes the call's result, so the run continues and the agent can explain what happened.
//!
//! Observe: The `slow_report` output is a timeout message after about 1 s (not 30 s), and the agent
//!   still answers, telling the user the report did not finish. The run succeeds; the timeout is
//!   not an `Err`.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_timeout
//! ```

mod common;

use common::print;

use std::time::Duration;

use opai_agents::{function_tool, Agent, RunOptions, Runner};

/// Build the quarterly report (takes a long time).
// `timeout` is in seconds. Without a limit this tool would block the run for 30 s.
#[function_tool(timeout = 1)]
async fn slow_report() -> String {
    tokio::time::sleep(Duration::from_secs(30)).await;
    "report ready".to_string()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![slow_report()]);

    let input = "Build the quarterly report.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);

    Ok(())
}
