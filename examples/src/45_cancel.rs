//! Stop a run
//!
//! Shows how to stop a streamed run from the caller's side with `RunResultStreaming::cancel`:
//! * `Immediate` aborts now, mid-response.
//! * `AfterTurn` lets the current turn (model call and its tools) finish first.
//! * `cancel_on_drop(true)` also stops the run when the handle is dropped, so an abandoned
//!   handle does not keep billing in the background.
//!
//! A cancelled run has no final output and is not an error.
//!
//! "Does not keep billing" is about your side of the connection, not the provider's: `Immediate`
//! aborts the task reading the response stream, so your process stops waiting on and paying
//! attention to it, but a provider that already generated and sent tokens before the abort reached
//! it may still count them on its end. The SDK cannot un-bill a token the provider already
//! produced; cancel as soon as you know you want to, since every token generated first is
//! out of your hands either way.
//!
//! Observe: The story stops after about 25 text deltas, and the last note reads `cancelled=true`,
//!   with no final output. Without the `cancel` call the story would run to its full length.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `OPENAI_API`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example cancel
//! ```

mod common;

use common::print;

use opai_agents::{Agent, CancelMode, RunOptions, Runner};

/// Stop after this many streamed text deltas.
const STOP_AFTER_DELTAS: usize = 25;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Storyteller")
        .instructions("You write short stories.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let input = "Write a 200 word story about a lighthouse.";
    print::user(input);
    let mut streamed = Runner::run_streamed(agent, input, RunOptions::default())
        // Without it, dropping the handle would leave the run going (and billing you).
        .cancel_on_drop(true);

    let mut printer = common::stream::Printer::text_only();
    while let Some(event) = streamed.next_event().await {
        printer.feed(&event?)?;
        if printer.text_deltas == STOP_AFTER_DELTAS {
            // Swap in `AfterTurn` to compare: the current turn completes before the run stops.
            streamed.cancel(CancelMode::Immediate);
        }
    }
    printer.finish()?;
    let deltas = printer.text_deltas;

    // Cancelling ends the stream normally; check the end state rather than expecting an `Err`.
    print::note(&format!(
        "cancelled={} complete={} (after {deltas} deltas)",
        streamed.is_cancelled(),
        streamed.is_complete()
    ));
    Ok(())
}
