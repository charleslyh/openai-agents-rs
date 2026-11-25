//! Typed dependencies for tools (Rust-only)
//!
//! Python hands a run one context object. Rust runs carry a small typed map instead
//! (`Extensions`), with at most one value per type, so independent parts of an application can
//! each bring their own dependency (a database handle, a clock, the caller's id) without agreeing
//! on a single application-wide struct.
//!
//! * `RunOptions::with(value)` puts a value in the map.
//! * `ctx.context::<T>()` reads it (`Option`); `ctx.require::<T>()` reads it or fails with an error
//!   that names the tool and the type.
//! * `FunctionTool::require::<T>()` declares that a tool cannot work without one. The runner
//!   checks the declaration before the first model turn, so a missing dependency is a startup
//!   error naming the agent, the tool and the type, not a surprise in the middle of a
//!   conversation and not a billed model call.
//!
//! The example runs the same agent twice, once without the dependency and once with it. The number
//! of model calls shows that the first run never reached the model.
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
// Any `Send + Sync + 'static` type can be a dependency. The type is its key, so wrap plain
// values (like the id below) in your own struct.
struct Orders(HashMap<&'static str, &'static str>);

/// Who is calling; the tool uses it to scope the lookup.
struct CallerId(&'static str);

fn order_status_tool() -> FunctionTool {
    FunctionTool::typed(
        "order_status",
        "Look up the status of the caller's order.",
        |ctx, ()| async move {
            // Declared with `.require::<Orders>()` below, so this cannot fail in a started run.
            // `require` fails with a clear error if the dependency is missing; `context` returns
            // an `Option` for dependencies that are optional.
            let orders = ctx.require::<Orders>()?;

            // Optional: a missing caller id degrades instead of failing.
            let caller = ctx.context::<CallerId>().map_or("anonymous", |c| c.0);
            let status = orders.0.get(caller).copied().unwrap_or("no order found");
            Ok(json!({"caller": caller, "status": status}))
        },
    )
    // Declares the dependency up front, so a missing `Orders` is reported before the first
    // model call instead of in the middle of a conversation.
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

    // ---- With it: one value per type, added with `.with`. ----
    // `RunOptions::with` is where the application supplies its dependencies, per run. A server
    // would build these from the request (the user, a database handle) and keep the agent shared.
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
