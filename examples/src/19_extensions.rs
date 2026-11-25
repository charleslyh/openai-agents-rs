//! Typed dependencies for tools (Rust-only)
//!
//! Shows how to give tools the dependencies they need (a database handle, the caller's id)
//! without one application-wide context struct. A run carries a typed map, `Extensions`, with at
//! most one value per type:
//! * `RunOptions::with(value)` puts a value in the map.
//! * `ctx.context::<T>()` reads it as an `Option`; `ctx.require::<T>()` fails with an error naming
//!   the tool and the type.
//! * `FunctionTool::require::<T>()` declares that a tool cannot work without one. The runner
//!   checks this before the first model turn, so a missing dependency is a startup error, not a
//!   surprise mid-conversation and not a billed model call.
//!
//! The same agent runs twice, without and then with the dependency; the number of model calls
//! shows that the first run never reached the model.
//!
//! Observe: Without `Orders`: `model calls: 0` and an error naming the tool and type. With it: one
//!   or two model calls and an answer about `u-7`'s order (`shipped`). Zero model calls in the
//!   first case is the point.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example extensions
//! ```

mod common;

use common::print;
use common::spy::Spy;

use std::collections::HashMap;
use std::sync::Arc;

use opai_agents::{Agent, FunctionTool, Model, RunOptions, Runner};
use serde_json::json;

/// A stand-in for a database handle.
// The type is the key, so wrap plain values (like the caller id below) in a struct of their own.
struct Orders(HashMap<&'static str, &'static str>);

/// Who is calling; the tool uses it to scope the lookup.
struct CallerId(&'static str);

fn order_status_tool() -> FunctionTool {
    FunctionTool::typed(
        "order_status",
        "Look up the status of the caller's order.",
        |ctx, ()| async move {
            // Required: `.require::<Orders>()` below guarantees it exists in a started run.
            let orders = ctx.require::<Orders>()?;

            // Optional: a missing caller id degrades instead of failing.
            let caller = ctx.context::<CallerId>().map_or("anonymous", |c| c.0);
            let status = orders.0.get(caller).copied().unwrap_or("no order found");
            Ok(json!({"caller": caller, "status": status}))
        },
    )
    // Declared up front, so a missing `Orders` fails the run before any model call.
    .require::<Orders>()
}

fn agent() -> Result<(Agent, Arc<Spy>), Box<dyn std::error::Error>> {
    let spy = Spy::new(common::model()?);
    let agent = Agent::new("Support")
        .instructions("Use order_status to answer where the customer's order is.")
        .model(Arc::clone(&spy) as Arc<dyn Model>)
        .tools(vec![order_status_tool()]);
    Ok((agent, spy))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---- Without the dependency: the run is refused before any model call. ----
    let (agent_without, spy) = agent()?;
    let outcome = Runner::run(&agent_without, "Where is my order?", RunOptions::new()).await;
    print::tag_block(
        "without `Orders`",
        &format!(
            "model calls: {}\nresult     : {}",
            spy.calls().len(),
            outcome
                .map(|_| "ok".to_string())
                .unwrap_or_else(|e| e.to_string())
        ),
    );

    // ---- With it: dependencies are supplied per run, the agent stays shared. ----
    // A server would build these from the request (the user, a database handle).
    let (agent_with, spy) = agent()?;
    let options = RunOptions::new()
        .with(Orders(HashMap::from([
            ("u-7", "shipped"),
            ("u-8", "processing"),
        ])))
        .with(CallerId("u-7"));
    let result = Runner::run(&agent_with, "Where is my order?", options).await?;
    print::tag_block(
        "with `Orders` and `CallerId`",
        &format!(
            "model calls: {}\nanswer     : {}",
            spy.calls().len(),
            result.final_output_as_str().unwrap_or_default()
        ),
    );
    Ok(())
}
