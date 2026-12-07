//! Run settings
//!
//! The same agent is often reused by callers with different needs: one wants deterministic,
//! cheap answers, another needs resilience against a flaky provider, another needs a hard stop on
//! a run that keeps calling tools instead of finishing. These knobs are per-run rather than baked
//! into the agent, so one definition serves all of them:
//! * `ModelSettings` (temperature, retry policy for transient errors) in `RunConfig`.
//! * `RunOptions::max_turns`, a safety net against a run that never finishes.
//!
//! Observe: Only a short answer to `Hello!`; these settings do not show in the output, so change
//!   them in the code and compare. Their effect is on what is sent (temperature) and on failure
//!   handling (retries, `max_turns`).
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example settings
//! ```

mod common;

use common::print;

use opai_agents::{retry_policies, Agent, ModelRetrySettings, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // Settings belong to the run, so the same agent can run with different ones.
    let options = RunOptions::new()
        // Fails the run after this many model turns instead of looping forever on tool calls.
        .max_turns(5)
        // Shortcuts for common parameters; `tune` below reaches any other field.
        .temperature(0.2)
        // Only network failures are retried, at most twice. `model_retry` covers the other options.
        .tune(|s| s.retry = Some(ModelRetrySettings::new(2, retry_policies::network_error())));

    let input = "Hello!";
    print::user(input);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
