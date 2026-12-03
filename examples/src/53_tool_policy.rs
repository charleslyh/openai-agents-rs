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
//! The agent is asked for three refunds: a small one runs, a large one is declined while
//! resolving the run's `RunState` pause, and one for an unknown order fails with the tool's own
//! failure text.
//!
//! Observe: Three refunds: the small one succeeds, the large one is declined on resume, and
//!   the unknown order fails with the tool's own failure text rather than the generic one.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_policy
//! ```

mod common;

use common::print;

use opai_agents::{
    async_trait, Agent, AgentsError, FunctionTool, RunOptions, Runner, ToolContext, ToolMeta,
    ToolResolution, TypedTool,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

/// The arguments of one `refund_order` call.
#[derive(Deserialize, JsonSchema)]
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
        if !["A-1001", "A-1002"].contains(&args.order_id.as_str()) {
            return Err(AgentsError::tool(format!("no order {}", args.order_id)));
        }
        Ok(json!({
            "order": args.order_id,
            "refunded_cents": args.amount_cents
        }))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Support")
        .instructions("Call refund_order once for every refund requested, then summarize.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![FunctionTool::from_typed(RefundTool)]);

    let input = "Refund order A-1001 for 500 cents, order A-1002 for 50000 cents, \
                 and order A-9999 for 700 cents.";
    print::user(input);

    let options = RunOptions::new();
    let result = Runner::run(&agent, input, options.clone()).await?;

    // Stand in for the human decision: the large refund pauses, and is declined here.
    let result = common::hitl::resolve_until_done(&agent, result, &options, |state, item| {
        state.resolve(item, ToolResolution::reject("large refund declined"));
    })
    .await?;
    print::run_items(&result);
    Ok(())
}
