//! Parallel tool calls
//!
//! Web demo checklist: "Parallel tool calls".
//!
//! With `parallel_tool_calls` on, the model can ask for several tools in one turn, and the
//! runner executes them concurrently (bounded by `ToolExecutionConfig`).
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
        .tools(vec![get_weather()]);

    let options = RunOptions::new()
        // `parallel_tool_calls` (model side): ask for several tool calls in one turn.
        .tune(|s| s.parallel_tool_calls = Some(true))
        .tools(|t| {
            *t = t
                .clone()
                // `concurrency` (runner side): how many of those calls execute at once.
                .execution(ToolExecutionConfig::new().concurrency(4))
        });

    // Each tool sleeps 500 ms: with concurrency 4 the two calls overlap, so the tool phase takes
    // about 0.5 s instead of 1 s.
    let input = "Compare the weather in Paris and Tokyo.";
    print::user(input);

    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
