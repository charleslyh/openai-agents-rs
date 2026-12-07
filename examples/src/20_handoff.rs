//! Multi-agent handoff
//!
//! Shows the basic way to split work between agents: a triage agent hands the conversation to a
//! specialist. After the handoff the specialist answers the user directly, so the agent that
//! produced the answer (`last_agent_name`) is not the one the run started with.
//!
//! By default the specialist receives the *entire* history, including Triage's own tool calls and
//! the handoff call itself -- not just the user's original message. If the specialist must not see
//! that (an internal note, a tool result meant only for Triage), see `handoff_advanced`'s
//! `input_filter`, which rewrites what the next agent receives.
//!
//! Observe: `last agent: Billing`, and the conversation shows a `transfer_to_billing` call under
//!   `[agent(Triage)]` before the answer under `[agent(Billing)]`. `last agent: Triage` means no
//!   handoff took place.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example handoff
//! ```

mod common;

use common::print;

use opai_agents::{handoff, Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `handoff_description` is read by the *triage* model, so describe the work this agent takes,
    // not how it behaves.
    let billing = Agent::new("Billing")
        .handoff_description("Handles billing and invoice questions.")
        .instructions("You answer billing questions briefly and clearly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let triage = Agent::new("Triage")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .instructions(
            "You are a triage agent. For billing or invoice questions, hand off to Billing. \
             Otherwise answer briefly yourself.",
        )
        // The model sees this as a `transfer_to_billing` tool; calling it is the handoff.
        .handoffs(vec![handoff(billing)]);

    let input = "What do I owe on my last invoice?";
    print::user(input);

    let result = Runner::run(&triage, input, RunOptions::new()).await?;

    // `new_items` spans both agents: the `transfer_to_billing` call under Triage, then the answer
    // under Billing.
    print::run_items(&result);

    Ok(())
}
