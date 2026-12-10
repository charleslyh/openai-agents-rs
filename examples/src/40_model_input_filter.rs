//! Model input filter: rewrite what leaves the process (Python: `call_model_input_filter`)
//!
//! A `CallModelInputFilter` sees each turn's model input (instructions and input items) right
//! before the request is sent, and returns the version to send. There is one hook per run; to
//! apply several unrelated rewrites, call them in sequence inside it — the order is then plain
//! Rust, visible in one place:
//!
//! * `redact_emails` replaces e-mail addresses in the conversation with `[email]`, so personal data
//!   never reaches the provider.
//! * `add_note` appends a line to the system instructions.
//!
//! Only the request is rewritten. The conversation the caller holds (the `RunResult` input, the
//! session) keeps the original text; the model alone sees the redacted one.
//!
//! The example prints exactly what the model was given, as opposed to what the caller passed in.
//!
//! Observe: The input as the caller passed it contains the e-mail address; what the model was given
//!   contains `[email]` and the added note. The caller's own input stays unchanged.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example model_input_filter
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::{
    Agent, CallModelData, CallModelInputFilter, ModelInputData, RunHooks, RunOptions, Runner,
};
use serde_json::Value;

// Cross-cutting rules (redaction, prompt additions, caps) belong here rather than in every agent.

fn redact(text: &str) -> String {
    text.split(' ')
        .map(|word| if word.contains('@') { "[email]" } else { word })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Redacts the `content` / `text` strings anywhere in an input item.
fn redact_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match child {
                    Value::String(s) if key == "content" || key == "text" => *s = redact(s),
                    other => redact_value(other),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(redact_value),
        _ => {}
    }
}

/// Step 1: replace every word that looks like an e-mail address.
fn redact_emails(data: &mut ModelInputData) {
    data.input.iter_mut().for_each(redact_value);
}

/// Step 2: append a fixed line to the system instructions.
fn add_note(data: &mut ModelInputData, note: &str) {
    data.instructions = Some(match data.instructions.take() {
        Some(existing) => format!("{existing}\n{note}"),
        None => note.to_string(),
    });
}

/// The one hook a run gets: both steps, in the order written here.
fn redact_and_note() -> CallModelInputFilter {
    Arc::new(|data: CallModelData| {
        Box::pin(async move {
            let mut input = data.model_data;
            redact_emails(&mut input);
            add_note(&mut input, "Never repeat personal data.");
            Ok(input)
        })
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The hooks fire after the filter, so the trace records what actually leaves the process.
    let trace = Trace::new();
    let agent = Agent::new("Assistant")
        .instructions("You help users draft short e-mails.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let options = RunOptions::new()
        .model_input_filter(redact_and_note())
        .hooks(trace.clone() as Arc<dyn RunHooks>);

    let input = "Write to alice@example.com about the invoice.";
    print::user(input);

    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);

    // Compare with the caller's input above: only the model's copy is redacted.
    let call = trace.calls().remove(0);
    print::tag_block(
        "model received",
        &format!(
            "instructions: {}\ninput       : {}",
            call.instructions.replace('\n', " | "),
            call.input
        ),
    );
    Ok(())
}
