//! Streaming a run
//!
//! Shows how to consume a run as it happens instead of waiting for the final result:
//! * `Runner::run_streamed` returns a handle at once; `next_event` yields `StreamEvent`s.
//! * Text arrives as token deltas, so a UI can type the answer out live.
//! * The stream ends when the run does; a failed run surfaces as an `Err` item.
//!
//! Only `StreamEvent` is used here: `common::stream::Printer` shows how to render those events,
//! and is the file to read for the events this example does not name. Tools are covered in later
//! examples; nothing here depends on them.
//!
//! Observe: The reply appears token by token rather than all at once. If the text only appears at
//!   the end, streaming is not in effect.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `OPENAI_API`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example streamed
//! ```

mod common;

use common::print;

use opai_agents::{Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Storyteller")
        .instructions("Answer in a few short sentences.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // The run proceeds in the background; reading the handle is what hands you each event.
    print::user("Tell me about recursion in programming.");
    let mut streamed = Runner::run_streamed(
        agent,
        "Tell me about recursion in programming.",
        RunOptions::default(),
    );

    // Swap the printer for your own `match` on `StreamEvent` to drive a real UI.
    let mut printer = common::stream::Printer::text_only();

    while let Some(event) = streamed.next_event().await {
        printer.feed(&event?)?;
    }
    printer.finish()?;

    Ok(())
}
