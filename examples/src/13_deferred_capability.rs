//! Loading a capability on demand (X-021)
//!
//! A capability marked `deferred` stays out of the prompt: the model sees one catalog line and a
//! framework tool, `load_capability`, and none of the capability's tools until it asks for them.
//! That keeps a large tool collection from costing context on every turn.
//!
//! After the transcript, the example lists the tool names each model call was offered, so the
//! change is visible: first `load_capability`, then `query`.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example deferred_capability
//! ```

mod common;

use common::print;
use common::spy::Spy;

use std::sync::Arc;

use opai_agents::prelude::*;
use opai_agents::{function_tool, NamedCapability};

/// Count the customers in the orders database.
#[function_tool]
async fn customer_count() -> String {
    "3 customers".to_string()
}

/// A bundle that is only worth its context when the model actually needs the database.
// `deferred(..)` keeps the bundle's tools and instructions out of the prompt. The model sees one
// line (the description) in a catalog, and a loader tool it can call to pull the bundle in.
// This saves tokens when an agent has many capabilities and most runs use few of them.
fn database() -> NamedCapability {
    CapabilityParts::new()
        .tool(customer_count())
        .instructions("Use `customer_count` for anything about how many customers there are.")
        .deferred("look up customer data in the orders database")
        .named("database")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The spy records what each model call is offered, then asks the real model.
    let spy = Spy::new(common::model()?);

    let agent = Agent::new("Analyst")
        .instructions("Answer questions about the shop's data.")
        .model(Arc::clone(&spy) as Arc<dyn Model>)
        .capability(database());

    let input = "How many customers are there? Look at the database.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::new()).await?;
    print::run_items(&result);

    // `customer_count` is only offered once the model has asked to load `database`.
    for (i, call) in spy.calls().iter().enumerate() {
        print::note(&format!(
            "model call {}: tools offered {:?}",
            i + 1,
            call.tools
        ));
    }
    Ok(())
}
