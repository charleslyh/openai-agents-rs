//! A structured tool: one type for the tool, one for its arguments (Rust-only)
//!
//! `#[function_tool]` fits a stateless function. When a tool is a component with its own state,
//! declare it as a type instead:
//!
//! - `RefundArgs` is the shape of one call. Field doc comments become the parameter descriptions
//!   the model reads; an enum field restricts the model to a closed set of reasons.
//! - `RefundTool` holds the state. `#[derive(ToolMeta)]` takes the name from `#[tool(..)]` and
//!   the description from the doc comment; `impl TypedTool::run` receives parsed arguments and
//!   returns a typed result.
//! - `FunctionTool::from_typed` turns it into the tool the runner executes.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example structured_tool
//! ```

mod common;

use common::print;

use std::sync::atomic::{AtomicUsize, Ordering};

use opai_agents::prelude::*;
use opai_agents::{async_trait, ToolMeta, TypedTool};

/// The arguments of one `refund_order` call.
#[derive(opai_agents::serde::Deserialize, opai_agents::schemars::JsonSchema)]
#[serde(crate = "opai_agents::serde")]
#[schemars(crate = "opai_agents::schemars")]
struct RefundArgs {
    /// Order to refund, as shown to the customer ("A-1001").
    order_id: String,
    /// Why the customer is being refunded.
    reason: RefundReason,
}

/// The reasons the refund policy knows. The model must pick one.
#[derive(
    opai_agents::serde::Deserialize,
    opai_agents::serde::Serialize,
    opai_agents::schemars::JsonSchema,
)]
#[serde(crate = "opai_agents::serde", rename_all = "snake_case")]
#[schemars(crate = "opai_agents::schemars")]
enum RefundReason {
    /// The goods arrived broken.
    Damaged,
    /// The wrong goods were sent.
    WrongItem,
    /// The customer changed their mind.
    ChangedMind,
}

/// Refund an order.
#[derive(ToolMeta)]
#[tool(name = "refund_order")]
struct RefundTool {
    /// The tool's own state, kept for as long as the tool lives.
    issued: AtomicUsize,
}

/// What the tool answers with: a typed result instead of a loose `Value`.
#[derive(opai_agents::serde::Serialize)]
#[serde(crate = "opai_agents::serde")]
struct Refund {
    order_id: String,
    reason: RefundReason,
    /// Which refund this tool has issued, counting from one.
    number: usize,
}

#[async_trait]
impl TypedTool for RefundTool {
    type Args = RefundArgs;
    type Output = Refund;

    async fn run(&self, args: RefundArgs, _ctx: &ToolContext) -> Result<Refund, AgentsError> {
        let number = self.issued.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(Refund {
            order_id: args.order_id,
            reason: args.reason,
            number,
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let refund = FunctionTool::from_typed(RefundTool {
        issued: AtomicUsize::new(0),
    });

    let agent = Agent::new("Support")
        .model(common::model()?)
        .tools(vec![refund]);

    let input = "Please refund order A-1001, the box arrived damaged.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
