//! Tool input guardrail
//!
//! Shows how to validate what the model is about to do with one specific tool. The `known-city`
//! guardrail runs before the `get_weather` body and sees the arguments the model chose:
//! * `reject_content` skips the tool and gives the model a message as the tool result, so the run
//!   carries on and the model can correct itself.
//! * `raise_exception` would abort the run instead.
//!
//! Observe: For Atlantis the tool output is the guardrail's rejection message and the model relays
//!   the error; the run still succeeds. For Paris the tool runs normally. The recorded guardrail
//!   decisions are printed last.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_input_guardrail
//! ```

mod common;

use common::print;

use opai_agents::{
    Agent, FunctionTool, RunOptions, Runner, ToolGuardrailFunctionOutput, ToolInputGuardrail,
};
use serde_json::{json, Value};

const KNOWN_CITIES: [&str; 4] = ["paris", "tokyo", "london", "berlin"];

// Unlike a run-level input guardrail, this one is scoped to a single tool's arguments.
fn known_city() -> ToolInputGuardrail {
    ToolInputGuardrail::new("known-city", |data| async move {
        let args: Value = serde_json::from_str(&data.context.tool_arguments).unwrap_or(Value::Null);
        let city = args
            .get("city")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        // Rejecting (rather than raising) keeps the run alive so the model can explain or retry.
        if KNOWN_CITIES.contains(&city.as_str()) {
            ToolGuardrailFunctionOutput::allow(json!({"city": city}))
        } else {
            print::note(&format!("known-city rejected `{city}`"));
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
        .model_settings(common::model_settings())
        .tools(vec![get_weather()]);

    // "Atlantis" is not in the list, so the guardrail rejects the call and the model has to
    // relay the error. Ask about Paris instead and the tool runs normally.
    let input = "What is the weather in Atlantis?";
    print::user(input);
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);

    // Every guardrail decision is recorded on the result, for audit or tests.
    print::note(&format!(
        "tool input guardrail results: {}",
        result.tool_input_guardrail_results.len()
    ));
    Ok(())
}
