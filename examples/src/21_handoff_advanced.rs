//! Handoffs under control: name, arguments, history and availability
//!
//! `handoff` shows the plain form, which is enough for a simple transfer. Production use often
//! needs more control over it: an audit trail of *why* the model handed off, a next agent that
//! sees a cleaned-up history instead of the previous agent's tool noise, or a transfer that only
//! exists for some plans or roles. A handoff is also a tool the model calls, and four things about
//! it can be set independently to cover these cases; each function below isolates one:
//!
//! * [`custom_tool_name`] -- `with_tool_name` replaces the generated `transfer_to_<agent>`.
//! * [`handoff_arguments`] -- `with_on_handoff_input(schema, ..)` makes the model say *why* it is
//!   handing off, and runs your callback with the parsed arguments (log it, open a ticket).
//! * [`input_filter`] -- `with_input_filter` rewrites the conversation before the next agent gets
//!   it: drop tool noise, trim to the last few turns, remove what it must not know.
//! * [`dynamic_availability`] -- `enabled(ToolEnabled::dynamic(..))` decides from the run
//!   context whether a handoff exists this turn. A disabled handoff is not in the model's tool
//!   list at all, so it cannot be chosen by mistake or by prompt injection.
//!
//! Observe: `custom_tool_name` offers `escalate_to_billing` instead of `transfer_to_billing`.
//!   `handoff_arguments` captures a non-empty `reason`. `input_filter` shows that Refunds received
//!   only the customer's own message, not Triage's tool calls or the handoff turn. `dynamic_availability`
//!   offers one more handoff tool on the `enterprise` plan than on `free`.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example handoff_advanced
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use opai_agents::{
    handoff, handoff_input_filter, Agent, RunHooks, RunOptions, Runner, ToolEnabled,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

type ExampleResult = Result<(), Box<dyn std::error::Error>>;

/// `with_tool_name` replaces the generated `transfer_to_<agent>` with a name of your choosing, so
/// the model's tool list reads like the rest of your API instead of leaking the target agent's
/// internal name.
async fn with_custom_tool_name() -> ExampleResult {
    let billing = Agent::new("Billing")
        .handoff_description("Handles billing and invoice questions.")
        .instructions("Answer billing questions briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let trace = Trace::new();
    let triage = Agent::new("Triage")
        .instructions("Hand off billing questions.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        // KEYPOINT: `with_tool_name` replaces the generated `transfer_to_<agent>`.
        .handoffs(vec![handoff(billing).tool_name("escalate_to_billing")]);

    Runner::run(
        &triage,
        "What do I owe on my last invoice?",
        RunOptions::new().hooks(Arc::clone(&trace) as Arc<dyn RunHooks>),
    )
    .await?;

    print::tag_block(
        "with_tool_name",
        &format!("tools offered to the model: {:?}", trace.calls()[0].tools),
    );
    Ok(())
}

/// `with_on_handoff_input` makes the model state *why* it is handing off: a JSON Schema
/// constrains the arguments, and the parsed value runs your callback (log it, open a ticket) a
/// plain `handoff` cannot reach.
async fn with_typed_arguments() -> ExampleResult {
    let refunds = Agent::new("Refunds")
        .handoff_description("Issues refunds.")
        .instructions("Issue the refund the customer asks for and confirm it briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let sink = Arc::clone(&captured);
    let to_refunds = handoff(refunds)
        .on_handoff_input(
            json!({
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "Why this is a refund case."}},
                "required": ["reason"]
            }),
            move |_ctx, input| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(input);
                    Ok(())
                }
            },
        )
        .expect("a valid schema");

    let triage = Agent::new("Triage")
        .instructions("Route the customer to Refunds by handing off, and say why.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .handoffs(vec![to_refunds]);

    Runner::run(
        &triage,
        "I was charged twice for order A-1001.",
        RunOptions::new(),
    )
    .await?;

    let reasons: Vec<String> = captured
        .lock()
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect();
    print::tag_block(
        "with_on_handoff_input",
        &format!("reason given for handoff: {reasons:?}"),
    );

    Ok(())
}

/// `with_input_filter` rewrites the conversation before the next agent sees it. Here Refunds sees
/// only the customer's own messages: not Triage's tool calls, not the handoff turn itself.
async fn with_input_filter() -> ExampleResult {
    let refunds = Agent::new("Refunds")
        .handoff_description("Issues refunds.")
        .instructions("Issue the refund the customer asks for and confirm it briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let trace = Trace::new();
    let to_refunds = handoff(refunds).input_filter(handoff_input_filter(|mut data| async move {
        data.pre_handoff_items.clear();
        data.new_items.clear();
        Ok(data)
    }));

    let triage = Agent::new("Triage")
        .instructions("Route the customer to Refunds by handing off.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .handoffs(vec![to_refunds]);

    Runner::run(
        &triage,
        "I was charged twice for order A-1001.",
        RunOptions::new().hooks(Arc::clone(&trace) as Arc<dyn RunHooks>),
    )
    .await?;

    let refunds_input = trace
        .calls()
        .iter()
        .find(|call| call.agent == "Refunds")
        .map_or("(the model did not hand off)".to_string(), |call| {
            call.input.to_string()
        });
    print::tag_block(
        "with_input_filter",
        &format!("what Refunds received: {refunds_input}"),
    );
    Ok(())
}

/// Carried in the run context; the model never sees it.
struct Customer {
    plan: &'static str,
}

/// `enabled(ToolEnabled::dynamic(..))` decides per run, from the run context, whether a
/// handoff is offered at all. Disabled means absent from the model's tool list -- it cannot be
/// chosen by mistake or by prompt injection, unlike a handoff that exists but is merely refused.
async fn with_dynamic_availability() -> ExampleResult {
    for plan in ["free", "enterprise"] {
        let legal = Agent::new("Legal")
            .handoff_description("Handles contracts and disputes.")
            .instructions("Answer questions about contracts and disputes briefly.")
            .model(common::model()?)
            .model_settings(common::model_settings());
        let to_legal = handoff(legal).enabled(ToolEnabled::dynamic(|ctx, _agent| async move {
            ctx.context::<Customer>()
                .is_some_and(|c| c.plan == "enterprise")
        }));
        let triage = Agent::new("Triage")
            .instructions("Route contract questions to Legal by handing off.")
            .model(common::model()?)
            .model_settings(common::model_settings())
            .handoffs(vec![to_legal]);

        let trace = Trace::new();
        Runner::run(
            &triage,
            "We need to review our contract.",
            RunOptions::new()
                .insert_context(Customer { plan })
                .hooks(Arc::clone(&trace) as Arc<dyn RunHooks>),
        )
        .await?;

        print::tag_block(
            &format!("enabled ({plan} plan)"),
            &format!("tools offered to the model: {:?}", trace.calls()[0].tools),
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExampleResult {
    with_custom_tool_name().await?;
    with_typed_arguments().await?;
    with_input_filter().await?;
    with_dynamic_availability().await?;
    Ok(())
}
