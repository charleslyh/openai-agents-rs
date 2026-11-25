//! Watching a sub-agent work: `AsToolConfig::on_stream`
//!
//! Shows how to stream a nested agent. In `agents_as_tools` the outer run only waits while a
//! translator runs; `on_stream` closes that gap:
//! * The nested agent runs in streaming mode and every one of its events goes to your handler,
//!   while the outer run still waits for the tool result, which is unchanged.
//! * Each `AgentToolStreamEvent` says which nested agent and which tool call produced it, so one
//!   handler can serve several agent-tools or parallel calls.
//! * The handler is awaited per event: a slow handler slows the nested run instead of queueing events.
//!
//! Observe: Each nested translator gets a heading and its text arrives as it is generated, while
//!   the outer tool call is still pending. Output only after the tool returns would mean
//!   `on_stream` is not in effect.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `EXAMPLE_INPUT`.
//!
//! ```bash
//! EXAMPLE_INPUT="Translate 'Good morning' to French and Spanish." \
//!   cargo run -p opai-agents-examples --example agents_as_tools_stream
//! ```

mod common;

use common::print;
use common::stream::Printer;

use std::sync::{Arc, Mutex};

use opai_agents::{Agent, AsToolConfig, RunOptions, Runner};

fn translator(
    language: &str,
    model: &Arc<dyn opai_agents::Model>,
    printer: &Arc<Mutex<Printer>>,
) -> opai_agents::FunctionTool {
    let printer = Arc::clone(printer);
    let last_call = Arc::new(Mutex::new(String::new()));
    Agent::new(format!("{language}_translator"))
        .instructions(format!(
            "You translate the user's message to {language}. Reply with the translation only."
        ))
        .model(Arc::clone(model))
        .as_tool(
            AsToolConfig {
                name: Some(format!("translate_to_{}", language.to_lowercase())),
                description: Some(format!("Translate the user's message to {language}")),
                ..Default::default()
            }
            // `update` identifies the nested agent and tool call, which matters once several run at once.
            .on_stream(move |update| {
                let printer = Arc::clone(&printer);
                let last_call = Arc::clone(&last_call);
                async move {
                    let mut printer = printer.lock().unwrap();
                    let mut last = last_call.lock().unwrap();

                    // A heading where a nested run starts, then its text as it arrives.
                    if *last != update.tool_call_id {
                        *last = update.tool_call_id.clone();
                        print::note(&format!("{} via {}", update.agent_name, update.tool_name));
                    }

                    // Nested events are ordinary stream events, so the usual printer works on them.
                    let _ = printer.feed(&update.event);
                }
            }),
        )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;
    let printer = Arc::new(Mutex::new(Printer::text_only()));

    let orchestrator = Agent::new("orchestrator_agent")
        .instructions(
            "You are a translation agent. You use the tools given to you to translate. \
             If asked for multiple translations, you call the relevant tools in order. \
             Then list the translations. You never translate on your own.",
        )
        .model(Arc::clone(&model))
        .tools(vec![
            translator("French", &model, &printer),
            translator("Spanish", &model, &printer),
        ]);

    let input = common::example_input("Translate 'Hello, world!' to French and Spanish.");
    print::user(&input);
    let result = Runner::run(&orchestrator, input, RunOptions::default()).await?;

    print::run_result(&result);
    Ok(())
}
