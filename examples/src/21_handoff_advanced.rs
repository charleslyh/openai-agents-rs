//! Handoffs under control: arguments, history and availability
//!
//! `handoff` shows the plain form. A handoff is also a tool the model calls, and four things
//! about it can be set:
//!
//! * **Its arguments.** `with_on_handoff_input(schema, ..)` makes the model say *why* it is
//!   handing off, and runs your callback with the parsed arguments (log it, open a ticket).
//! * **Its name.** `with_tool_name` replaces the generated `transfer_to_<agent>`.
//! * **What the next agent sees.** `with_input_filter` rewrites the conversation before the next
//!   agent gets it: drop tool noise, trim to the last few turns, remove what it must not know.
//! * **Whether it exists this turn.** `with_is_enabled(ToolEnabled::dynamic(..))` decides from the
//!   run context. A disabled handoff is not in the model's tool list at all, so it cannot be
//!   chosen by mistake or by prompt injection.
//!
//! The example prints exactly what each side received:
//!
//! 1. A customer on the `free` plan asks for a refund. Triage hands off to Refunds with a reason;
//!    the filter keeps only the customer's own messages for Refunds.
//! 2. The same Triage on the `enterprise` plan is offered one more handoff (to Legal).
//!
//! Observe: Free plan block: one handoff tool offered, a non-empty reason, final agent `Refunds`,
//!   and the input Refunds received holds only the customer's own messages. Enterprise block: the
//!   tool list has one more handoff (Legal).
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

/// Carried in the run context; the model never sees it.
struct Customer {
    plan: &'static str,
}

struct Scene {
    triage: Agent,
    reasons: Arc<Mutex<Vec<Value>>>,
}

fn scene() -> Result<Scene, Box<dyn std::error::Error>> {
    let refunds = Agent::new("Refunds")
        .instructions("Issue the refund the customer asks for and confirm it briefly.")
        .handoff_description("Issues refunds.")
        .model(common::model()?);

    let legal = Agent::new("Legal")
        .instructions("Answer questions about contracts and disputes briefly.")
        .handoff_description("Handles contracts and disputes.")
        .model(common::model()?);

    let reasons = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&reasons);

    // Each `.with_*` below changes one aspect of the handoff; none are required.
    let to_refunds = handoff(refunds)
        .with_tool_name("escalate_to_refunds")
        .with_on_handoff_input(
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
        .expect("a valid schema")
        // Refunds sees the customer's messages only: not Triage's tool calls, not the handoff turn.
        .with_input_filter(handoff_input_filter(|mut data| async move {
            data.pre_handoff_items.clear();
            data.new_items.clear();
            Ok(data)
        }));

    // Availability is decided per run from the context. When it returns false the handoff is
    // not in the tool list at all, so the model cannot pick it.
    let to_legal = handoff(legal).with_is_enabled(ToolEnabled::dynamic(|ctx, _agent| async move {
        ctx.context::<Customer>()
            .is_some_and(|c| c.plan == "enterprise")
    }));

    let triage = Agent::new("Triage")
        .instructions(
            "Route the customer to the right team by handing off, and say why you are doing it.",
        )
        .model(common::model()?)
        // Handoffs built with `handoff(..)` and plain agents can be mixed here.
        .handoffs(vec![to_refunds, to_legal]);
    Ok(Scene { triage, reasons })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One trace for the whole run: each call carries the agent that made it, so Triage's and
    // Refunds' calls are told apart by `agent` instead of by wrapping each model.
    let trace = Trace::new();
    let hooks = || trace.clone() as Arc<dyn RunHooks>;

    // ---- 1. Free plan: one handoff offered, a reason captured, history filtered. ----
    let free = scene()?;
    let result = Runner::run(
        &free.triage,
        "I was charged twice for order A-1001.",
        // The plan travels in the run context; the model never sees it, only its effect.
        RunOptions::new()
            .context(Customer { plan: "free" })
            .hooks(hooks()),
    )
    .await?;

    let reasons: Vec<String> = free
        .reasons
        .lock()
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect();
    let calls = trace.calls();
    let refunds_input = calls
        .iter()
        .find(|call| call.agent == "Refunds")
        .map_or("(the model did not hand off)".to_string(), |call| {
            call.input.to_string()
        });
    print::tag_block(
        "free plan",
        &format!(
            // `concat!` hides the literal from `format!`, so no inline `{name}` captures here.
            concat!(
                "tools offered to the model : {:?}\n",
                "reason given for handoff   : {:?}\n",
                "final agent                : {}\n",
                "answer                     : {}\n",
                "what Refunds received      : {}",
            ),
            calls[0].tools,
            reasons,
            result.last_agent_name,
            result.final_output_as_str().unwrap_or_default(),
            refunds_input,
        ),
    );

    // ---- 2. Enterprise plan: the same agent, one more handoff available. ----
    let enterprise = scene()?;
    let before = trace.calls().len();
    Runner::run(
        &enterprise.triage,
        "We need to review our contract.",
        RunOptions::new()
            .context(Customer { plan: "enterprise" })
            .hooks(hooks()),
    )
    .await?;
    print::tag_block(
        "enterprise plan",
        &format!(
            "tools offered to the model : {:?}",
            trace.calls()[before].tools
        ),
    );
    Ok(())
}
