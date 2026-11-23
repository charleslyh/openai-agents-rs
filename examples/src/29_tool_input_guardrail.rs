//! Tool input guardrail
//!
//! Web demo checklist: "Tool input guardrail".
//!
//! `known-city` runs before the `get_weather` body and rejects cities the tool has no data
//! for. `reject_content` replaces the call with a message for the model; the run carries on.
//! (`raise_exception` would stop the run instead.)
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_input_guardrail
//! ```

mod common;

use opai_agents::{
    Agent, FunctionTool, RunOptions, Runner, ToolGuardrailFunctionOutput, ToolInputGuardrail,
};
use serde_json::{json, Value};

const KNOWN_CITIES: [&str; 4] = ["paris", "tokyo", "london", "berlin"];

// A *tool* input guardrail sees the arguments the model chose for one specific tool call, before
// the tool runs. Use it to validate or block what the model is about to do.
fn known_city() -> ToolInputGuardrail {
    ToolInputGuardrail::new("known-city", |data| async move {
        let args: Value = serde_json::from_str(&data.context.tool_arguments).unwrap_or(Value::Null);
        let city = args
            .get("city")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        // Three outcomes are possible: `allow` runs the tool, `reject_content` skips the tool and
        // gives the model this message as the tool result (the run goes on), and
        // `raise_exception` aborts the run. Rejecting lets the model correct itself.
        if KNOWN_CITIES.contains(&city.as_str()) {
            ToolGuardrailFunctionOutput::allow(json!({"city": city}))
        } else {
            common::fmt::print_note(&format!("known-city rejected `{city}`"));
            ToolGuardrailFunctionOutput::reject_content(
                format!(
                    "Blocked: unknown city. Supported cities: {}.",
                    KNOWN_CITIES.join(", ")
                ),
                json!({"city": city}),
            )
        }
    })
}

/// The tool's arguments: `FunctionTool::typed` derives the schema hand-written JSON would have
/// described, and parses the model's arguments into it.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// A city the service has data for.
    city: String,
}

fn get_weather() -> FunctionTool {
    FunctionTool::typed(
        "get_weather",
        "Get the weather for a known city",
        |_ctx, WeatherArgs { city }| async move {
            Ok(json!(format!("The weather in {city} is sunny, 18C.")))
        },
    )
    // Guardrails are attached to the tool, so they travel with it wherever it is used.
    .with_tool_input_guardrails(vec![known_city()])
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Weather")
        .instructions("Use get_weather and report the result. Relay any tool error to the user.")
        .model(common::model()?)
        .tools(vec![get_weather()]);

    // "Atlantis" is not in the list, so the guardrail rejects the call and the model has to
    // relay the error. Ask about Paris instead and the tool runs normally.
    let input = "What is the weather in Atlantis?";
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    common::fmt::print_user(input);
    common::fmt::print_final_output("Weather", result.final_output_as_str().unwrap_or_default());

    // Every guardrail decision is recorded on the result, for audit or tests.
    common::fmt::print_note(&format!(
        "tool input guardrail results: {}",
        result.tool_input_guardrail_results.len()
    ));
    Ok(())
}
