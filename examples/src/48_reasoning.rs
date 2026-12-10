//! Thinking / reasoning
//!
//! A reasoning model's answer is easier to trust and debug when you can see the thinking that led
//! to it, instead of only the final text. This covers the two parts needed to get that: asking
//! the model to think, and reading what it thought.
//!
//! - **Asking**: `RunOptions::reasoning(..)` sets a typed `Reasoning`. The adapter maps it per API:
//!   the Responses API gets the `reasoning` object (`effort`, `summary`), Chat Completions gets
//!   `reasoning_effort` (its only reasoning field). A model *name* resolved through a provider
//!   can carry the effort too: `Agent::new(..).model("o4-mini:high")`.
//! - **Reading**: thinking arrives as `response.reasoning_summary_text.delta` /
//!   `response.reasoning_text.delta` wire events, before the answer's
//!   `response.output_text.delta`. `wire_events::parse` turns them into typed `WireEvent`s. Servers
//!   that return their chain of thought (DeepSeek `reasoning_content`, ...) show up the same way.
//!
//! Observe: Thinking text is printed apart from the answer and arrives before it. A model that
//!   returns no reasoning prints none, which is a model property, not an error.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL` (a reasoning model). Optional: `OPENAI_BASE_URL`,
//! `OPENAI_API`, `REASONING_EFFORT` (`low` | `medium` | `high`, default `high`).
//!
//! ```bash
//! cargo run -p opai-agents-examples --example reasoning
//! ```

mod common;

use common::print;

use opai_agents::{Agent, Reasoning, ReasoningEffort, ReasoningSummary, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reasoning models think before they answer, and the effort setting trades quality for
    // latency and cost. Try `REASONING_EFFORT=low` against the default to compare.
    let effort = std::env::var("REASONING_EFFORT").unwrap_or_else(|_| "high".into());

    let agent = Agent::new("Thinker")
        .instructions("Solve the problem. Give the answer in one short sentence.")
        .model(common::model()?);

    // `summary` asks for a readable summary of the thinking (OpenAI does not return the raw
    // chain of thought). Chat Completions has no such field and ignores it.
    let options = RunOptions::new().model_settings(opai_agents::ModelSettings {
        reasoning: Some(
            Reasoning::effort(ReasoningEffort::from(effort.as_str()))
                .with_summary(ReasoningSummary::Auto),
        ),
        ..Default::default()
    });

    let input = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. \
                 How much does the ball cost?";

    // Streaming is where the thinking shows up: reasoning text arrives as its own events,
    // before the answer, and the printer shows it apart from the answer text.
    print::user(input);
    let mut streamed = Runner::run_streamed(agent, input, options);
    let mut printer = common::stream::Printer::text_only();
    while let Some(event) = streamed.next_event().await {
        printer.feed(&event?)?;
    }
    printer.finish()?;

    if printer.reasoning_chars == 0 {
        print::note(
            "no reasoning text was streamed: use a reasoning model, and with the Responses API \
             an organization allowed to receive reasoning summaries",
        );
    } else {
        print::note(&format!(
            "{} characters of thinking",
            printer.reasoning_chars
        ));
    }
    Ok(())
}
