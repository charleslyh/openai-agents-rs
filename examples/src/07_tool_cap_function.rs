//! Function tools
//!
//! Shows how to give an agent a capability with `#[function_tool]`:
//! * A plain Rust function becomes a tool; its doc comment is the description the model reads,
//!   and its typed parameters become the JSON schema.
//! * One run spans several model turns: the model asks for the tool, the runner executes it, and
//!   the model answers from the result.
//! * Rust does not allow doc comments (or any custom attribute) directly on a bare function
//!   parameter, so a plain `city: String` parameter cannot carry its own description. Wrapping it
//!   in a one-field newtype lets the parameter carry a description: the newtype's doc comment
//!   becomes that parameter's `description` in the JSON schema. The argument is still a plain
//!   string on the wire (`{"city": "Tokyo"}`), not an object, because serde/schemars treat a
//!   one-field tuple struct as transparent.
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

/// City name to get the weather for.
// A one-field newtype whose doc comment becomes the `city` parameter's description below; it
// stays a plain `string` in the schema because serde/schemars serialize it transparently.
#[derive(opai_agents::serde::Deserialize, opai_agents::schemars::JsonSchema)]
#[serde(crate = "opai_agents::serde")]
#[schemars(crate = "opai_agents::schemars")]
struct City(String);

/// Get the current weather for a city.
// Write the doc comment for the model: it decides from this text when to call the tool.
#[function_tool]
async fn get_weather(city: City) -> String {
    format!("The weather in {} is sunny with wind, 14-20C.", city.0)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .model(common::model()?)
        .model_settings(common::model_settings())
        // The macro leaves a same-named function that builds the tool value.
        .tools(vec![get_weather()]);

    let input = "What's the weather in Tokyo?";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);

    Ok(())
}
