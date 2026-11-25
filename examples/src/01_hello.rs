//! Hello world: the smallest useful agent
//!
//! Shows the minimum needed to get an answer out of an agent:
//! * `instructions` fix the agent's persona for every run.
//! * `Runner::run` drives one run to completion and returns a `RunResult`.
//! * The result carries the final output (and usage, items, ...); here we only print the output.
//!
//! Observe: One `[user]` block and one reply written as a haiku (three short lines). That the
//!   persona from `instructions` took effect is the pass condition.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example hello
//! ```

mod common;

use common::print;

use opai_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The agent is pure configuration with no per-conversation state, so it can be reused
    // across runs and shared between tasks.
    let agent = Agent::new("Assistant")
        .instructions("You only respond in haikus.")
        .model(common::model()?);

    // Per-run settings live in `RunOptions`; the defaults are all this example needs.
    let input = "Tell me about recursion in programming.";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::new()).await?;
    // `print::run_result` shows the final output, which is all a simple caller needs from the result.
    print::run_result(&result);
    Ok(())
}
