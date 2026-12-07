//! Agents as tools (orchestration)
//!
//! Shows a synthesizer that delegates to specialist agents by calling them as tools:
//! * `Agent::as_tool` wraps a translator so the synthesizer can call it; the translator runs a
//!   full nested run and its final output comes back as the tool result.
//!
//! Each call is an independent, one-shot nested run: `AsToolConfig` controls what *context* it
//! gets (inherit the outer run's, isolate it, or pass an explicit value) but there is no session
//! wired in, so a second call to the same tool does not remember the first one. If the specialist
//! needs to recall earlier calls, give it a session explicitly through the context you pass in.
//! * Unlike a handoff, the synthesizer stays in charge: it gets each translation back as a tool
//!   result and decides what to do next, including writing the final answer itself.
//!
//! Observe: Calls to `translate_to_french` and `translate_to_spanish`, each followed by its tool
//!   result, then a final answer written by the synthesizer itself that combines both. The
//!   synthesizer never translates on its own, only the tools do.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example agents_as_tools
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Agent, AsToolConfig, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    let spanish = Agent::new("spanish_agent")
        .instructions("You translate the user's message to Spanish")
        .model(Arc::clone(&model))
        .model_settings(common::model_settings());

    let french = Agent::new("french_agent")
        .instructions("You translate the user's message to French")
        .model(Arc::clone(&model))
        .model_settings(common::model_settings());

    let synthesizer = Agent::new("synthesizer_agent")
        .instructions(
            "You are a translation agent. You use the tools given to you to translate. \
             If asked for multiple translations, you call the relevant tools in order, then \
             write one final response that presents every translation you collected. \
             You never translate on your own, you always use the provided tools.",
        )
        .model(Arc::clone(&model))
        .model_settings(common::model_settings())
        // The synthesizer keeps control: each translator's output returns to it as a tool
        // result, and it writes the final answer itself -- no second agent is needed.
        .tools(vec![
            spanish.as_tool(AsToolConfig {
                // The synthesizer's model sees these, so write them as a tool, not as an agent.
                name: Some("translate_to_spanish".into()),
                description: Some("Translate the user's message to Spanish".into()),
                ..Default::default()
            }),
            french.as_tool(AsToolConfig {
                name: Some("translate_to_french".into()),
                description: Some("Translate the user's message to French".into()),
                ..Default::default()
            }),
        ]);

    let msg = "Translate 'Hello, world!' to French and Spanish.";
    print::user(msg);

    let synthesizer_result = Runner::run(&synthesizer, msg, RunOptions::default()).await?;

    print::run_items(&synthesizer_result);
    Ok(())
}
