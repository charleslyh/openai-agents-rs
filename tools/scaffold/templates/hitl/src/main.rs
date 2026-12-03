//! An agent whose tool call waits for a human.
//!
//! The tool is marked `needs_resolution`, so the run pauses with the call as a
//! [`RunResult::interruptions`] entry; resolve each one on a [`RunState`] and resume with
//! [`Runner::run_state`]. Approving, rejecting and answering the call yourself are the three
//! resolutions — `ToolResolution::Run`, `ToolResolution::reject(..)` and
//! `ToolResolution::output(..)`.
//!
//! Non-interactive use: `AGENTS_AUTO=approve` or `AGENTS_AUTO=reject`.

use opai_agents::prelude::*;
use opai_agents::function_tool;

/// Refund an order; spends real money.
#[function_tool]
async fn refund(order_id: String) -> String {
    format!("Refunded {order_id}.")
}

#[tokio::main]
async fn main() -> Result<(), AgentsError> {
    let agent = Agent::new("Refunds")
        .instructions("Refund the order the user names.")
        .tools(vec![refund().with_needs_resolution(true)]);
    let input = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Refund order 1234.".to_string());

    let auto = std::env::var("AGENTS_AUTO").unwrap_or_default();
    let options = opai_agents::zero_config_options()?;
    let mut result = Runner::run(&agent, input, options.clone()).await?;

    // A run waiting for approval returns early with `interruptions`; loop because a resumed
    // run may pause again (another call, or the same one in a later turn).
    while result.status() == RunStatus::Interrupted {
        let mut state = result.to_state()?;
        for item in result.interruptions.clone() {
            println!("Tool `{}` wants to run with {}", item.tool_name, item.arguments);
            let resolution = match auto.as_str() {
                "approve" => ToolResolution::Run,
                "reject" => ToolResolution::reject("The user rejected this call."),
                _ => {
                    println!("Approve? [y/N] ");
                    let mut line = String::new();
                    std::io::stdin().read_line(&mut line).ok();
                    if line.trim().eq_ignore_ascii_case("y") {
                        ToolResolution::Run
                    } else {
                        ToolResolution::reject("The user rejected this call.")
                    }
                }
            };
            state.resolve(&item, resolution);
        }
        result = Runner::run_state(&agent, state, options.clone()).await?;
    }

    println!("{}", result.final_output_as_str().unwrap_or_default());
    Ok(())
}
