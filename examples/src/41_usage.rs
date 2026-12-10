//! Usage accounting
//!
//! Shows how to see what a run cost: `RunResult::usage` aggregates requests and tokens across
//! every model call of the run. Token counts only appear when the provider is asked for them
//! (`ModelSettings::include_usage`), which is why this example requests it.
//!
//! Observe: A final `usage:` line with non-zero requests, input tokens (and how many were cached),
//!   output tokens and a total. With tools, requests is more than one. All zeros means the provider
//!   did not report usage.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example usage
//! ```

mod common;

use common::print;

use opai_agents::{Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // Some APIs omit token counts unless asked, and the numbers below would stay at zero.
    let options = RunOptions::new().model_settings(opai_agents::ModelSettings {
        include_usage: Some(true),
        ..Default::default()
    });

    let input = "Summarise what an agent SDK does.";
    print::user(input);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);

    // A run with tools makes several model calls, so `requests` can exceed one.
    let usage = &result.usage;
    print::note(&format!(
        "usage: {} requests, {} input tokens ({} cached), {} output tokens, {} total",
        usage.requests,
        usage.input_tokens,
        usage.input_tokens_details.cached_tokens,
        usage.output_tokens,
        usage.total_tokens
    ));
    Ok(())
}
