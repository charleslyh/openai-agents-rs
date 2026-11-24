//! Tool policy: annotations decide what a call needs (Rust-only)
//!
//! A `#[derive(ToolMeta)]` tool declares its policy once, next to its type:
//!
//! - Field annotations such as `#[schemars(range)]` constrain the arguments the model may send.
//! - `needs_approval_if` reads the parsed arguments of each call and pauses the run when a
//!   person should decide.
//! - `on_failure` says what the model reads when a call fails, instead of the SDK's generic
//!   "An error occurred while running the tool" text.
//!
//! A scripted model sends three calls: a small refund runs, a large one is declined by the
//! in-process resolver, and an unparsable one comes back as the tool's own failure text. No API
//! key is needed.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_policy
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{
    async_trait, Agent, AgentsError, FunctionTool, RunOptions, Runner, ToolContext, ToolMeta,
    ToolResolution, TypedTool,
};
use serde_json::{json, Value};

/// The arguments of one `refund_order` call.
#[derive(opai_agents::serde::Deserialize, opai_agents::schemars::JsonSchema)]
#[serde(crate = "opai_agents::serde")]
#[schemars(crate = "opai_agents::schemars")]
struct RefundArgs {
    /// Order to refund, as shown to the customer ("A-1001").
    order_id: String,
    /// Amount in cents, at least 1.
    #[schemars(range(min = 1))]
    amount_cents: u64,
}

/// Large refunds wait for a person. The predicate sees the parsed arguments of each call.
fn is_large(args: &RefundArgs) -> bool {
    args.amount_cents > 10_000
}

/// Refund an order.
#[derive(ToolMeta)]
#[tool(
    name = "refund_order",
    needs_approval_if = is_large,
    on_failure = "Refund failed: {error}"
)]
struct RefundTool;

#[async_trait]
impl TypedTool for RefundTool {
    type Args = RefundArgs;
    type Output = Value;

    async fn run(&self, args: RefundArgs, _ctx: &ToolContext) -> Result<Value, AgentsError> {
        Ok(json!({
            "order": args.order_id,
            "refunded_cents": args.amount_cents
        }))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let call = |arguments: &str, call_id: &str| {
        ModelStep::from(ItemHelpers::function_tool_call(
            "refund_order",
            arguments,
            call_id,
        ))
    };
    let model = Arc::new(ScriptedModel::new([
        call(r#"{"order_id":"A-1001","amount_cents":500}"#, "c1"),
        call(r#"{"order_id":"A-1002","amount_cents":50000}"#, "c2"),
        call(r#"{"order_id":"A-1003","amount_cents":"lots"}"#, "c3"),
        ModelStep::from(ItemHelpers::text_message("All three calls were answered.")),
    ]));

    let agent = Agent::new("Support")
        .model(model)
        .tools(vec![FunctionTool::from_typed(RefundTool)]);

    let input = "Process three refunds: A-1001 for 500 cents, A-1002 for 50000 cents, and A-1003 for an unreadable amount.";
    print::user(input);

    // Stand in for the human decision: the large refund pauses, and is declined here.
    let options = RunOptions::new()
        .resolve_with(|_call| async { ToolResolution::reject("large refund declined") });
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
