//! Getting started: the smallest useful agent
//!
//! Four things, and nothing else: build an agent, give it a persona and a model, run it once,
//! read the conversation as it happens.
//!
//! * `Agent::new(name)` is the whole state: persona, model, tools, settings. Building one makes no
//!   request.
//! * `instructions` are sent as the system prompt on every call, so the persona holds for the
//!   whole run.
//! * `Runner::run` drives the run to completion (model call, any tools, the final answer) and
//!   returns a `RunResult` holding the final output, the items, the usage.
//! * The terminal transcript is not this file's job: `Narrator` is a `RunHooks`, and hooks observe
//!   a run without changing it. Remove `.hooks(..)` and the run is silent but identical.
//!
//! `common::model()` builds the model from the environment; `common::model_settings()` is the
//! harness default of reasoning off, which keeps the reply short.
//!
//! Observe: one `[user]` block and one reply written as a haiku (three short lines). That the
//!   persona from `instructions` took effect is the pass condition.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example getting_started
//! ```

mod common;

use common::narrator::Narrator;
use opai_agents::{Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("You only respond in haikus.")
        // you can specify the model on your own. see `common::model()` for more details
        .model(common::model()?)
        // using common model settings to disable reasoning by default.
        // see `common::model_settings()` for more details
        .model_settings(common::model_settings());

    let run_options = RunOptions::new()
        // using narrator to print the running details other than println one by one
        .hooks(Narrator::new());

    Runner::run(
        &agent,
        "Tell me about recursion in programming.",
        run_options,
    )
    .await?;

    Ok(())
}
