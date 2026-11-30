//! A paused run that outlives the process (Rust-only)
//!
//! An approval can take hours. `hitl` shows `resolve_with` (the run waits inside one process) and
//! a hand-rolled JSON file; this example shows the supported way to park a run: a
//! `RunStateStore`. `FileRunStateStore` writes each paused run to its own file, under a key you
//! choose (an order id, a ticket number), with an optional time to live. Redis and Postgres have
//! the same trait, so a worker on another machine can pick the run up.
//!
//! The example plays two "processes" in one program:
//!
//! 1. The first process runs the agent. The model asks to call `refund`, which needs approval, so
//!    the run pauses. The state is saved under the key `ticket-42`, and everything in memory is
//!    dropped.
//! 2. The second process builds a brand-new agent, loads `ticket-42`, approves the call and
//!    resumes. The refund tool runs and the model gives its final answer. The state is deleted.
//!
//! Set `AGENTS_STATE_KEY` to sign the stored state with HMAC-SHA256: a state whose file was edited
//! by hand (say, to turn a rejection into an approval) then fails to load instead of resuming.
//! Without the variable the store warns and writes unsigned states.
//!
//! Observe: Process 1 ends with the run paused and the state saved under `ticket-42`; process 2
//!   loads it, approves, and the refund result and final answer appear. A second load of the key
//!   finds nothing. With `AGENTS_STATE_KEY` set, editing the stored file makes loading fail.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example run_state_store
//! AGENTS_STATE_KEY=change-me cargo run -p opai-agents-examples --example run_state_store
//! ```

mod common;

use common::{paths, print};

use std::time::Duration;

use opai_agents::{function_tool, Agent, FileRunStateStore, RunOptions, RunStateStore, Runner};

const KEY: &str = "ticket-42";

/// Refund an order.
#[function_tool(needs_approval)]
async fn refund(order: String) -> String {
    format!("refunded:{order}")
}

/// The agent both "processes" use.
///
/// The agent itself is never stored, only the paused run is, so the resuming side must be able to
/// build the same agent again (same name, same tools).
fn new_agent() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new("Support")
        .instructions("Refund the order the customer names.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![refund()]))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = paths::example_path("agents-run-states")?;

    // ---- Process 1: run until the approval is needed, park the run, exit. ----
    {
        // A store keeps paused runs under a key you choose. `from_env` signs them when
        // `AGENTS_STATE_KEY` is set, so a tampered file is rejected on load.
        let store = FileRunStateStore::from_env(&dir)?;
        let result = Runner::run(
            &new_agent()?,
            "Please refund order A-1001.",
            RunOptions::new(),
        )
        .await?;
        if !result.is_interrupted() {
            return Err("the model did not ask for the refund, so there is nothing to park".into());
        }

        for call in &result.interruptions {
            // The resumed run's transcript prints the executed calls; this marks the pause.
            print::note(&format!(
                "process 1: pending approval {} {}",
                call.tool_name, call.arguments
            ));
        }
        store
            .save(
                KEY,
                &result.to_state()?,
                Some(Duration::from_secs(24 * 3600)),
            )
            .await?;
        print::note(&format!(
            "process 1: saved the run under `{KEY}` (signed: {})",
            store.is_signed()
        ));
        // The result, the agent and the model are dropped here. Only the file is left.
    }

    // ---- Process 2: a fresh agent, the stored run, a decision. ----
    let store = FileRunStateStore::from_env(&dir)?;
    // `None` means there is nothing to resume: the key never existed, expired, or was already
    // resumed and deleted.
    let Some(mut state) = store.load(KEY).await? else {
        return Err(format!("no paused run under `{KEY}` (expired or already resumed)").into());
    };
    print::note(&format!(
        "process 2: loaded `{KEY}`: {} pending call(s)",
        state.interruptions.len()
    ));

    for call in state.interruptions.clone() {
        print::note(&format!("process 2: a human approves {}", call.tool_name));
        // This is where a human's decision would be applied; the state records it.
        state.approve(&call, false);
    }

    let result = Runner::run_state(&new_agent()?, state, RunOptions::new()).await?;

    // Delete once resumed, so the same approval cannot be replayed.
    store.delete(KEY).await?;
    print::run_items(&result);
    Ok(())
}
