//! Streaming run events
//!
//! Shows how to consume a run as it happens instead of waiting for the final result:
//! * `Runner::run_streamed` returns a handle at once; `next_event` yields `StreamEvent`s.
//! * Text arrives as token deltas, so a UI can type the answer out live.
//! * Tool calls and their results appear in the same stream, in order.
//!
//! `common::stream::Printer` does the rendering; read it to see which events exist.
//!
//! Observe: The reply appears token by token rather than all at once, and the `how_many_jokes` call
//!   and its result show up before the jokes. If the text only appears at the end, streaming is not
//!   in effect.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `OPENAI_API`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example streamed
//! ```

mod common;

use common::print;

use opai_agents::{function_tool, Agent, RunOptions, Runner};

/// Return how many jokes to tell (1-5).
// The tool exists so the stream contains tool events as well as text.
#[function_tool]
fn how_many_jokes() -> i64 {
    3
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Joker")
        .instructions("First call the `how_many_jokes` tool, then tell that many short jokes.")
        .model(common::model()?)
        .tools(vec![how_many_jokes()]);

    // The run proceeds in the background; reading the handle is what hands you each event.
    print::user("Hello");
    let mut streamed = Runner::run_streamed(agent, "Hello", RunOptions::default());

    // Swap the printer for your own `match` on `StreamEvent` to drive a real UI.
    let mut printer = common::stream::Printer::new();

    // The stream ends with the run; a failed run surfaces as an `Err` item.
    while let Some(event) = streamed.next_event().await {
        printer.feed(&event?)?;
    }
    printer.finish()?;

    Ok(())
}
