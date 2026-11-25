//! Agents as tools (orchestration)
//!
//! Shows an orchestrator that delegates to specialist agents by calling them as tools:
//! * `Agent::as_tool` wraps a translator so the orchestrator can call it; the translator runs a
//!   full nested run and its final output comes back as the tool result.
//! * Unlike a handoff, the orchestrator stays in charge and decides what to do with each result.
//! * A second agent then reviews the translations: chaining agents is plain Rust code, not an SDK feature.
//!
//! Observe: Calls to `translate_to_french` and `translate_to_spanish`, one `translation step` note
//!   per message, and a final answer from the synthesizer that combines both. The orchestrator
//!   itself never translates.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `EXAMPLE_INPUT`.
//!
//! ```bash
//! EXAMPLE_INPUT="Translate 'Hello, world!' to French and Spanish." \
//!   cargo run -p opai-agents-examples --example agents_as_tools
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Agent, AsToolConfig, ItemHelpers, RunItem, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    let spanish = Agent::new("spanish_agent")
        .instructions("You translate the user's message to Spanish")
        .handoff_description("An english to spanish translator")
        .model(Arc::clone(&model));

    let french = Agent::new("french_agent")
        .instructions("You translate the user's message to French")
        .handoff_description("An english to french translator")
        .model(Arc::clone(&model));

    let italian = Agent::new("italian_agent")
        .instructions("You translate the user's message to Italian")
        .handoff_description("An english to italian translator")
        .model(Arc::clone(&model));

    let orchestrator = Agent::new("orchestrator_agent")
        .instructions(
            "You are a translation agent. You use the tools given to you to translate. \
             If asked for multiple translations, you call the relevant tools in order. \
             You never translate on your own, you always use the provided tools.",
        )
        .model(Arc::clone(&model))
        // The orchestrator keeps control: each translator's output returns to it as a tool result.
        .tools(vec![
            spanish.as_tool(AsToolConfig {
                // The orchestrator's model sees these, so write them as a tool, not as an agent.
                name: Some("translate_to_spanish".into()),
                description: Some("Translate the user's message to Spanish".into()),
                ..Default::default()
            }),
            french.as_tool(AsToolConfig {
                name: Some("translate_to_french".into()),
                description: Some("Translate the user's message to French".into()),
                ..Default::default()
            }),
            italian.as_tool(AsToolConfig {
                name: Some("translate_to_italian".into()),
                description: Some("Translate the user's message to Italian".into()),
                ..Default::default()
            }),
        ]);

    // A separate agent run after the first, to show chaining runs in plain code.
    let synthesizer = Agent::new("synthesizer_agent")
        .instructions(
            "You inspect translations, correct them if needed, and produce a final concatenated response.",
        )
        .model(model);

    let msg = common::example_input("Translate 'Hello, world!' to French and Spanish.");
    print::user(&msg);

    let orchestrator_result = Runner::run(&orchestrator, msg, RunOptions::default()).await?;

    // Show the intermediate steps, which the final output of this run would hide.
    for item in &orchestrator_result.new_items {
        if let RunItem::Message(m) = item {
            let text = ItemHelpers::text_message_output(m);
            if !text.is_empty() {
                print::note(&format!("translation step: {text}"));
            }
        }
    }

    // `to_input_list` carries the whole first run into the second one. It ends with an assistant
    // message, and some models then answer with empty content, so a closing user turn is added.
    let mut synth_input = orchestrator_result.to_input_list();
    synth_input.push(serde_json::json!({
        "role": "user",
        "content": "Please produce the final concatenated response for the user now."
    }));

    let synthesizer_result = Runner::run(&synthesizer, synth_input, RunOptions::default()).await?;

    print::run_result(&synthesizer_result);
    Ok(())
}
