//! Function tools
//!
//! Shows how to give an agent a capability with `#[function_tool]`:
//! * A plain Rust function becomes a tool; its doc comment is the description the model reads,
//!   and its typed parameters become the JSON schema.
//! * One run spans several model turns: the model asks for the tool, the runner executes it, and
//!   the model answers from the result.
//!
//! Observe: A tool request for `get_weather` with `city: Tokyo`, then its output, then an answer
//!   that uses that output. A single model turn with no tool call means the tool was not used.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_cap_function
//! ```

mod common;

use common::print;

use opai_agents::{function_tool, Agent, RunOptions, Runner};

/// Get the current weather for a city.
// Write the doc comment for the model: it decides from this text when to call the tool.
#[function_tool]
async fn get_weather(city: String) -> String {
    format!("The weather in {city} is sunny with wind, 14-20C.")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Hello world")
        .instructions("You are a helpful agent. Use tools when they help answer the user.")
        .model(common::model()?)
        // The macro leaves a same-named function that builds the tool value.
        .tools(vec![get_weather()]);

    // `run_items` prints the tool call and its output as well, so the tool itself need not print.
    let input = "What's the weather in Tokyo?";
    print::user(input);
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
