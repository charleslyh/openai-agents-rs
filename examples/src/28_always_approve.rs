//! Sticky always_approve
//!
//! Shows how to approve a tool once for the rest of the run instead of being asked on every call:
//! `always_approve=true` on an approval means later calls to the same tool in this run no longer
//! pause. Rejection is not an error either: the model is told and can choose another action.
//!
//! `parallel_tool_calls(false)` forces the two `pay` calls into separate turns. Without it a model
//! that calls both in the same turn puts both in the same `interruptions` batch, before any
//! decision is recorded — `always_approve` only affects *later* turns, so it could not prevent the
//! second prompt in that batch.
//!
//! Observe: You are asked to approve `pay` once, for A100; the B200 call, in the next turn, does
//!   not ask again. If every call prompts, `always_approve` did not take effect.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `HITL_AUTO`.
//!
//! ```bash
//! HITL_AUTO=approve cargo run -p opai-agents-examples --example always_approve
//! ```

mod common;

use common::print;

use opai_agents::{function_tool, Agent, RunOptions, RunStatus, Runner};

/// Charge a payment for an invoice id.
// Pausing for approval suits actions with side effects (money, deletes, e-mail).
#[function_tool(needs_approval)]
async fn pay(invoice_id: String) -> String {
    // The final transcript prints this call; this line only marks that the tool really ran.
    print::note(&format!("pay executed for {invoice_id}"));
    format!("paid:{invoice_id}")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model_settings = common::model_settings();
    // One `pay` call per turn, so the second call is a later turn's decision, not part of the
    // same pause — the only way `always_approve` gets a chance to skip its prompt.
    model_settings.parallel_tool_calls = Some(false);

    let agent = Agent::new("cashier")
        .instructions(
            "You must call the `pay` tool once for invoice A100 and once for invoice B200. \
             Call them one at a time, never in the same turn. Do not skip either call. After \
             both succeed, summarize briefly.
             Do not call denied calls again.
             ",
        )
        .model(common::model()?)
        .model_settings(model_settings)
        .tools(vec![pay()]);

    let input = "Please pay invoices A100 and B200.";
    print::user(input);

    let mut result = Runner::run(&agent, input, RunOptions::default()).await?;

    // A run waiting for approval returns early with `interruptions`; loop because the model may
    // ask again after resuming.
    while result.status() == RunStatus::Interrupted {
        print::note(&format!("interruptions={}", result.interruptions.len()));
        // Decisions are recorded on the state, which is then handed back to the runner.
        let mut state = result.to_state()?;
        for item in result.interruptions.clone() {
            // The final transcript prints the executed calls; this marks the approval step.
            print::note(&format!(
                "approval requested: {} {}",
                item.tool_name, item.arguments
            ));
            if common::confirm("approve (sticky for rest of run)?")? {
                // This is the point of the example: later `pay` calls run without asking.
                state.approve(&item, true);
            } else {
                // The model receives this message as the call's result.
                state.reject(&item, false, Some("payment denied"));
            }
        }

        // Approved calls execute on resume.
        result = Runner::run_state(&agent, state, RunOptions::default()).await?;
    }

    print::run_items(&result);
    Ok(())
}
