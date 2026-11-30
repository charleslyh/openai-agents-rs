//! Parallel tool calls
//!
//! Shows the two settings that make several tool calls in one turn run at the same time:
//! * `parallel_tool_calls` is a model setting: it lets the model request several calls at once.
//! * `ToolExecutionConfig::concurrency` is a runner setting: how many of those calls execute together.
//!
//! Each tool sleeps 500 ms, so two overlapping calls take about 0.5 s instead of 1 s.
//!
//! Observe: Two `get_weather` requests (Paris and Tokyo) in the same turn, followed by both
//!   outputs, then one comparison. With `concurrency(1)` the run would take about 0.5 s longer; the
//!   overlap is what the setting buys.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example parallel_tools
//! ```

mod common;

use common::print;

use opai_agents::{function_tool, Agent, RunOptions, Runner, ToolExecutionConfig};

/// Get the weather for one city.
#[function_tool]
async fn get_weather(city: String) -> String {
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    format!("The weather in {city} is sunny, 18C.")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Weather")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_weather()]);

    let options = RunOptions::new()
        // Model side: allow several calls in one turn.
        .tune(|s| s.parallel_tool_calls = Some(true))
        .tools(|t| {
            *t = t
                .clone()
                // Runner side: without this the calls would still run one after another.
                .execution(ToolExecutionConfig::new().concurrency(4))
        });

    // Two cities invite two calls in the same turn.
    let input = "Compare the weather in Paris and Tokyo.";
    print::user(input);

    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
