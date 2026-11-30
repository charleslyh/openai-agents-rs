//! Typed tool arguments: `FunctionTool::typed`
//!
//! Shows what to reach for when `#[function_tool]`'s positional parameters are not enough:
//! * The arguments are a type of your own (`Thermostat`), so field doc comments become the
//!   parameter descriptions the model reads, an enum restricts a field to a closed set, and an
//!   `Option` field is optional for the model.
//! * `FunctionTool::typed` takes a name, a description and a closure, and parses each call's JSON
//!   into that type before your code runs, so the closure receives a value, not raw JSON.
//! * Because it is built at run time, the name and description can come from configuration.
//!
//! Still stateless; for a tool that holds its own state see `tool_cap_structured`.
//!
//! Observe: One `set_thermostat` request whose arguments match the type (`room` is one of the
//!   listed values, `celsius` is a number, `until` is present only if the user gave a time), and
//!   an output echoing what was set. The answer is built from that output.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_cap_typed
//! ```

mod common;

use common::print;

use opai_agents::{Agent, FunctionTool, RunOptions, Runner};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

/// The arguments of one `set_thermostat` call.
#[derive(Deserialize, JsonSchema)]
struct Thermostat {
    /// Which room to heat.
    room: Room,
    /// Target temperature in degrees Celsius.
    celsius: f64,
    /// Hold the temperature until this time of day ("18:30"); leave out to hold it indefinitely.
    until: Option<String>,
}

/// The rooms the thermostat can address. The model must pick one.
#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Room {
    Lounge,
    Bedroom,
    Kitchen,
}

fn set_thermostat() -> FunctionTool {
    FunctionTool::typed(
        "set_thermostat",
        "Set the target temperature of one room.",
        |_ctx, args: Thermostat| async move {
            let room = match args.room {
                Room::Lounge => "lounge",
                Room::Bedroom => "bedroom",
                Room::Kitchen => "kitchen",
            };
            Ok(json!({
                "room": room,
                "celsius": args.celsius,
                "until": args.until,
            }))
        },
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Home")
        .instructions("Use the thermostat tool to do what the user asks, then confirm briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![set_thermostat()]);

    let input = "Warm the bedroom to 21 degrees until 22:30.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
