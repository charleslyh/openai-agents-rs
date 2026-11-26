//! Getting started: the smallest useful agent
//!
//! Four things, and nothing else: build an agent, give it a persona and a model, run it once, read
//! the result.
//!
//! * `Agent::new(name)` is the whole state: persona, model, tools, settings. Building one makes no
//!   request.
//! * `instructions` are sent as the system prompt on every call, so the persona holds for the whole
//!   run.
//! * `Runner::run` drives the run to completion (model call, any tools, the final answer) and
//!   returns a [`RunResult`]. This is the value an application works with: `final_output` for the
//!   answer, `usage` for the tokens, `new_items` for what happened step by step.
//! * Printing is the example's job, not the SDK's: `print::user` echoes the question and
//!   `print::run_items` renders the result. Neither changes what the run returned.
//!
//! `common::model()` builds the model from the environment; `common::model_settings()` is the
//! harness default of reasoning off, which keeps the reply short.
//!
//! Observe: one `[user]` block and one reply written as a haiku (three short lines), then a
//!   `[result]` line read straight from `RunResult::final_output`. That the persona from
//!   `instructions` took effect is the pass condition.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example getting_started
//! ```

mod common;

use common::print;
use opai_agents::{Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("You only respond in haikus.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let input = "Tell me about recursion in programming.";
    print::user(input);

    // The result is the SDK's real output: hold on to it.
    let result = Runner::run(&agent, input, RunOptions::new()).await?;

    // A readable transcript: reasoning, tool calls and the model's messages.
    print::run_items(&result);

    // The same answer as data, which is what an application actually uses.
    print::tag("result", &result.final_output.to_string());
    Ok(())
}
