//! Multi-agent handoff
//!
//! Shows the basic way to split work between agents: a triage agent hands the conversation to a
//! specialist. After the handoff the specialist answers the user directly, so the agent that
//! produced the answer (`last_agent_name`) is not the one the run started with.
//!
//! Observe: `last agent: Billing`, and the items show a `transfer_to_billing` call before the
//!   answer. `last agent: Triage` means no handoff took place.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example handoff
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{handoff, Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    // `handoff_description` is read by the *triage* model, so describe the work this agent takes,
    // not how it behaves.
    let billing = Agent::new("Billing")
        .handoff_description("Handles billing and invoice questions.")
        .instructions("You answer billing questions briefly and clearly.")
        .model(Arc::clone(&model));

    let triage = Agent::new("Triage")
        .instructions(
            "You are a triage agent. For billing or invoice questions, hand off to Billing. \
             Otherwise answer briefly yourself.",
        )
        .model(model)
        // The model sees this as a `transfer_to_billing` tool; calling it is the handoff.
        .handoffs(vec![handoff(billing)]);

    let input = common::example_input("What do I owe on my last invoice?");
    print::user(&input);
    let result = Runner::run(&triage, input, RunOptions::default()).await?;

    // Confirms the handoff happened.
    print::note(&format!("last agent: {}", result.last_agent_name));
    print::run_items(&result);
    Ok(())
}
