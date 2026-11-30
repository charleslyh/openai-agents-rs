//! A structured tool: one type for the tool, one for its arguments (Rust-only)
//!
//! `#[function_tool]` fits a stateless function. When a tool is a component with its own state,
//! declare it as a type instead:
//! * `RefundArgs` is the shape of one call. Field doc comments become the parameter descriptions
//!   the model reads; an enum field restricts the model to a closed set of reasons.
//! * `RefundTool` holds the state. `#[derive(ToolMeta)]` takes the name from `#[tool(..)]` and the
//!   description from the doc comment; `TypedTool::run` receives parsed arguments and returns a
//!   typed result.
//! * `FunctionTool::from_typed` turns it into the tool the runner executes.
//!
//! Observe: One `refund_order` call whose arguments carry `order_id: A-1001` and `reason: damaged`,
//!   and an output with `number: 1`. The reason is always one of the three enum values.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_cap_structured
//! ```

mod common;

use common::print;

use std::sync::atomic::{AtomicUsize, Ordering};

use opai_agents::prelude::*;
use opai_agents::{async_trait, ToolMeta, TypedTool};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The arguments of one `refund_order` call.
#[derive(Deserialize, JsonSchema)]
struct RefundArgs {
    /// Order to refund, as shown to the customer ("A-1001").
    order_id: String,
    /// Why the customer is being refunded.
    reason: RefundReason,
}

/// The reasons the refund policy knows. The model must pick one.
#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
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
#[derive(Serialize)]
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
    // The counter lives in the tool value, so it persists across every call the agent makes.
    let refund = FunctionTool::from_typed(RefundTool {
        issued: AtomicUsize::new(0),
    });

    let agent = Agent::new("Support")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![refund]);

    let input = "Please refund order A-1001, the box arrived damaged.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
