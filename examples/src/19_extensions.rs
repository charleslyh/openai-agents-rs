//! Typed dependencies for tools (Rust-only)
//!
//! Shows how to give tools the dependencies they need (a database handle, the caller's id)
//! without one application-wide context struct. A run carries a typed map, `Extensions`, with at
//! most one value per type:
//! * `RunOptions::with(value)` puts a value in the map.
//! * `ctx.context::<T>()` reads it as an `Option`; `ctx.require::<T>()` fails with an error naming
//!   the tool and the type.
//! * `FunctionTool::require::<T>()` declares that a tool cannot work without one. The runner
//!   checks this before the first model turn, so a missing tool context is a startup error, not a
//!   surprise mid-conversation and not a billed model call.
//!
//! The same agent runs twice, with and then without the tool context. The first run prints only the
//! user message and the refusal, because it never reached the model; the second prints the whole
//! conversation, including the `order_status` call.
//!
//! Observe: Section "without": `[user]`, then a `[refused]` block whose text names the tool and the
//!   type, and no agent turn at all. Section "with": the `order_status` request and its output
//!   (`caller: u-7`, `status: shipped`), then an answer based on it.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example extensions
//! ```

mod common;

use common::print;

use std::collections::HashMap;

use opai_agents::{Agent, FunctionTool, RunOptions, Runner};
use serde_json::json;

/// A stand-in for a database handle.
// The type is the key, so wrap plain values (like the caller id below) in a struct of their own.
struct Orders(HashMap<&'static str, &'static str>);

/// Who is calling; the tool uses it to scope the lookup.
struct CallerId(&'static str);

/// Built as a typed tool rather than `#[function_tool]` so the tool context declaration lives in the
/// tool itself: whoever mounts it gets the `require` check without having to repeat it.
fn order_status_tool() -> FunctionTool {
    FunctionTool::typed(
        "order_status",
        "Look up the status of the caller's order.",
        |ctx, ()| async move {
            // Required: the `.require::<Orders>()` below guarantees it exists in a started run.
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

fn agent() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new("Support")
        .instructions("Use order_status to answer where the customer's order is.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![order_status_tool()]))
}

type ExampleResult = Result<(), Box<dyn std::error::Error>>;

const INPUT: &str = "Where is my order?";

/// Section 1: run with the tool context supplied for this run.
///
/// `Orders` satisfies the declaration, so the run starts; `CallerId` is optional and only narrows
/// the lookup to this caller. A server would build both from the request.
async fn with_tool_context_supplied() -> ExampleResult {
    print::note("with `Orders` and `CallerId`");
    let options = RunOptions::new()
        .insert_context(Orders(HashMap::from([
            ("u-7", "shipped"),
            ("u-8", "processing"),
        ])))
        .insert_context(CallerId("u-7"));
    print::user(INPUT);
    let result = Runner::run(&agent()?, INPUT, options).await?;
    print::run_items(&result);
    Ok(())
}

/// Section 2: run without supplying any dependency.
///
/// The tool declared `require::<Orders>()` and the run carries no `Orders`. The runner checks
/// declarations before the first model turn, so the run is refused there: the error names the tool
/// and the type, no model call is made and nothing is billed. `CallerId` is not part of the
/// refusal: the tool treats it as optional, so its absence alone would not stop the run.
async fn without_tool_context() -> ExampleResult {
    print::note("without `Orders`");
    print::user(INPUT);
    let outcome = Runner::run(&agent()?, INPUT, RunOptions::new()).await;
    match outcome {
        Ok(_) => print::note("unexpected: the run was not refused"),
        Err(error) => print::tag_block("refused", &error.to_string()),
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExampleResult {
    with_tool_context_supplied().await?;
    without_tool_context().await
}
