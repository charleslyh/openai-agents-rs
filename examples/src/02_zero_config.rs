//! Zero configuration: one line to a running agent (Rust-only, X-015)
//!
//! No key yet? The offline model answers locally, so you can see the loop work before you pay for
//! anything. Then set one variable and run the same line again.
//!
//! ```bash
//! AGENTS_OFFLINE=1 cargo run -p opai-agents-examples --example zero_config
//! OPENAI_API_KEY=sk-... OPENAI_MODEL=gpt-4o cargo run -p opai-agents-examples --example zero_config
//! DEEPSEEK_API_KEY=sk-... DEEPSEEK_MODEL=deepseek-chat cargo run -p opai-agents-examples --example zero_config
//! ```
//!
//! `opai_agents::run` picks the provider from the environment: a preset whose key is set, an
//! endpoint declared with `AGENTS_PROVIDER_1_ENDPOINT`, or the offline model with
//! `AGENTS_OFFLINE=1`.
//!
//! This example does not read `OPENAI_BASE_URL` (the `openai` preset is always the official
//! endpoint). For your own OpenAI-compatible server, declare a custom endpoint, which speaks Chat
//! Completions:
//!
//! ```bash
//! env -u OPENAI_API_KEY AGENTS_PROVIDER_1_ENDPOINT=http://HOST:PORT/v1 \
//!   AGENTS_PROVIDER_1_API_KEY=local AGENTS_MODEL=your-model \
//!   cargo run -p opai-agents-examples --example zero_config
//! ```
//!
//! Plain `http://` to a non-loopback host also needs `AGENTS_PROVIDER_INSECURE_HTTP=1`, because
//! the key and the conversation cross the network in clear text: use it on a trusted network only.

mod common;

use opai_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<(), AgentsError> {
    // `opai_agents::run` builds an agent and picks a provider from the environment: whichever
    // known API key is set, or the offline model when `AGENTS_OFFLINE=1`.
    let input = "What is Rust?";
    common::fmt::print_user(input);
    match opai_agents::run("You answer in one short sentence.", input).await {
        Ok(result) => common::fmt::print_final_output(
            "Assistant",
            result.final_output_as_str().unwrap_or_default(),
        ),
        Err(e) => {
            // Nothing configured is a normal way to start: say what to set.
            eprintln!("{e}");
            eprintln!(
                "\nSet one of OPENAI_API_KEY, DEEPSEEK_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, \
                 OPENROUTER_API_KEY or ANTHROPIC_API_KEY, or declare an endpoint with \
                 AGENTS_PROVIDER_1_ENDPOINT — or run this example with AGENTS_OFFLINE=1 to see \
                 it work without any of them."
            );
        }
    }
    Ok(())
}
