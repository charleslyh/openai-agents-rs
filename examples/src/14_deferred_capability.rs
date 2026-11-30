//! Loading a capability on demand (Rust-only)
//!
//! Shows how to keep a large tool collection from costing context on every turn. A capability
//! marked `deferred` stays out of the prompt: the model sees one catalog line and a framework
//! tool, `load_capability`, and gets the capability's own tools only after it asks for them.
//!
//! After the transcript the example lists the tool names offered on each model call, so the
//! change is visible: first `load_capability`, then `customer_count`.
//!
//! Observe: The model-call list at the end: the first call offers only `load_capability`, a later
//!   call also offers `customer_count`. If `customer_count` appears in the first call, the
//!   capability was not deferred.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example deferred_capability
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::prelude::*;
use opai_agents::{function_tool, NamedCapability, RunHooks};

/// Count the customers in the orders database.
#[function_tool]
async fn customer_count() -> String {
    "3 customers".to_string()
}

/// A bundle that is only worth its context when the model actually needs the database.
// The description passed to `deferred` is the only thing the model sees until it loads the bundle,
// so it must say when the bundle is worth loading.
fn database() -> NamedCapability {
    CapabilityParts::new()
        .tool(customer_count())
        .instructions("Use `customer_count` for anything about how many customers there are.")
        .deferred("look up customer data in the orders database")
        .named("database")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The trace records which tools each model call is offered, to make the deferral observable.
    let trace = Trace::new();

    let agent = Agent::new("Analyst")
        .instructions("Answer questions about the shop's data.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .capability(database());

    let input = "How many customers are there? Look at the database.";
    print::user(input);

    let options = RunOptions::new().hooks(trace.clone() as Arc<dyn RunHooks>);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);

    // Expect `customer_count` to be missing from the first call and present after loading.
    for (i, call) in trace.calls().iter().enumerate() {
        print::note(&format!(
            "model call {}: tools offered {:?}",
            i + 1,
            call.tools
        ));
    }
    Ok(())
}
