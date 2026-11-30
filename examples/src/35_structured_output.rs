//! Structured output (`output_type`)
//!
//! Shows how to get typed data from a model instead of free text:
//! * Declaring `output_type` makes the SDK send the type's JSON Schema to the provider
//!   (Responses: `text.format`, Chat Completions: `response_format`).
//! * The reply is validated against the schema; a mismatch surfaces as a model behavior error.
//! * `final_output_as` turns the validated JSON into your Rust type, so no parsing code is needed.
//!
//! Observe: The output is JSON in the declared shape, and the typed value printed afterwards has
//!   the same fields. A schema mismatch would appear as an error rather than loose text.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example structured_output
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Agent, AgentOutputSchema, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;

/// The shape the model must answer with.
///
/// `JsonSchema` produces the schema; `Deserialize` lets the SDK validate the reply.
// Field doc comments end up in the schema, so write them for the model.
#[derive(Debug, Deserialize, JsonSchema)]
struct WeatherReport {
    /// City the report is about.
    city: String,
    /// Temperature in Celsius.
    celsius: f32,
    /// One-line summary.
    summary: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Weather")
        .instructions("Always answer with the requested JSON object.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        // Without this the agent answers in free text.
        .output_type(Arc::new(AgentOutputSchema::of::<WeatherReport>()?));

    let question = "What is the weather in Paris right now? Answer in JSON.";

    print::user(question);
    let result = Runner::run(&agent, question, RunOptions::default()).await?;

    // The message shows the compact JSON the model wrote; `run_items` adds a `[final output]`
    // block with the validated value pretty-printed.
    print::run_items(&result);

    // The typed view: this is what application code would use.
    let report: WeatherReport = result.final_output_as::<WeatherReport>()?;
    print::note(&format!(
        "{}: {}°C — {}",
        report.city, report.celsius, report.summary
    ));
    Ok(())
}
