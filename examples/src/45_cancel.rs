//! Stop a run
//!
//! Two independent ways to stop a streamed run, each with its own trigger:
//!
//! * `cancel_by_call` -- your code decides, mid-stream, and calls
//!   [`RunResultStreaming::cancel`]. Use it when the stopping condition is something you can see
//!   while consuming events (a length cap, a content filter, a user pressing "stop").
//! * `cancel_by_drop` -- nobody calls `cancel`; the handle is simply dropped, and
//!   `cancel_on_drop(true)` makes that stop the run too. Use it when the consumer itself might
//!   disappear (an SSE client that disconnected, a request whose future was dropped) and no one is
//!   left to call `cancel`. This is **off by default**: without the call, dropping the handle
//!   leaves the run going to completion, spending tokens for a reader that no longer exists.
//!
//! `CancelMode::Immediate` aborts now, mid-response; `AfterTurn` lets the current turn (model call
//! and its tools) finish first. A cancelled run has no final output and is not an error.
//!
//! "Does not keep billing" is about your side of the connection, not the provider's: cancelling
//! stops your process waiting on the response, but a provider that already generated tokens before
//! the cancel reached it may still count them. The SDK cannot un-bill a token the provider already
//! produced; cancel as soon as you know you want to.
//!
//! Observe: `cancel by call` stops after 10 deltas and reports `cancelled=true complete=true`.
//!   `cancel by drop` stops after 5 and reports `run asked to stop=true`, read from the run's
//!   cancellation token *after* the handle is gone.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `OPENAI_API`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example cancel
//! ```

mod common;

use common::print;
use common::stream::Printer;

use opai_agents::{Agent, CancelMode, CancellationToken, RunOptions, Runner};

/// Stop the explicit-cancel path after this many streamed text deltas.
const STOP_AFTER_DELTAS: usize = 10;

/// Drop the handle in the other path after this many, so the story is clearly unfinished.
const DROP_AFTER_DELTAS: usize = 5;

const INPUT: &str = "Write a 200 word story about a lighthouse.";

fn storyteller() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new("Storyteller")
        .instructions("You write short stories.")
        .model(common::model()?)
        .model_settings(common::model_settings()))
}

/// The caller decides to stop while it is consuming the stream, then reads the handle's end state.
async fn cancel_by_call() -> Result<(), Box<dyn std::error::Error>> {
    print::user(INPUT);
    let mut streamed = Runner::run_streamed(storyteller()?, INPUT, RunOptions::default());

    let mut printer = Printer::text_only();
    while let Some(event) = streamed.next_event().await {
        printer.feed(&event?)?;
        if printer.text_deltas == STOP_AFTER_DELTAS {
            // The mode is an argument of `cancel`, and the two values differ: `Immediate` aborts
            // mid-response, while `AfterTurn` only sets a flag read before the next turn -- so in
            // this single-turn run it would stream the whole answer first.
            streamed.cancel(CancelMode::Immediate);
        }
    }
    printer.finish()?;

    // Cancelling ends the stream normally; check the end state rather than expecting an `Err`.
    print::note(&format!(
        "cancel by call: cancelled={} complete={} (after {} deltas)",
        streamed.is_cancelled(),
        streamed.is_complete(),
        printer.text_deltas
    ));
    Ok(())
}

/// Nobody calls `cancel`: the handle is dropped mid-stream and `cancel_on_drop(true)` stops the run.
///
/// The handle is gone by the time this returns, so the observation has to come from somewhere
/// else: `RunOptions::cancellation_token` hands us the same token the handle holds, and a cancel
/// (including the one `Drop` performs) sets it. Reading that token afterwards answers "was this run
/// asked to stop?", which is what the flag controls -- the handle itself is in no state to be asked.
async fn cancel_by_drop() -> Result<(), Box<dyn std::error::Error>> {
    let token = CancellationToken::new();
    let options = RunOptions::default().cancellation_token(token.clone());

    let mut printer = Printer::text_only();
    print::user(INPUT);
    {
        let mut streamed =
            Runner::run_streamed(storyteller()?, INPUT, options).cancel_on_drop(true);
        while let Some(event) = streamed.next_event().await {
            printer.feed(&event?)?;
            if printer.text_deltas >= DROP_AFTER_DELTAS {
                break;
            }
        }
        // `streamed` is dropped here, the way a disconnected SSE handler drops its handle.
    }
    printer.finish()?;

    print::tag(
        "cancel by drop",
        &format!(
            "run asked to stop={} (after {} deltas)",
            token.is_cancelled(),
            printer.text_deltas
        ),
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    cancel_by_call().await?;
    cancel_by_drop().await?;
    Ok(())
}
