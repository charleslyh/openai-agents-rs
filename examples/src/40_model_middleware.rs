//! Model middleware: rewrite what leaves the process (Rust-only)
//!
//! A `ModelMiddleware` sees each turn's model input (instructions and input items) right before
//! the request is sent, and returns the version to send. Several of them compose in the order they
//! were added, so unrelated concerns live in separate types instead of one big closure:
//!
//! * `RedactEmails` replaces e-mail addresses in the conversation with `[email]`, so personal data
//!   never reaches the provider.
//! * `AddNote` appends a line to the system instructions.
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
//! cargo run -p opai-agents-examples --example model_middleware
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use async_trait::async_trait;
use opai_agents::{
    Agent, AgentsError, ModelInputData, ModelMiddleware, ModelOptions, RunConfig,
    RunContextWrapper, RunHooks, RunOptions, Runner,
};
use serde_json::Value;

/// Replaces every word that looks like an e-mail address.
struct RedactEmailsInAnyContentOrText;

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

#[async_trait]
impl ModelMiddleware for RedactEmailsInAnyContentOrText {
    fn name(&self) -> &str {
        "redact_emails"
    }

    async fn prepare(
        &self,
        mut data: ModelInputData,
        _agent: &Agent,
        _context: &RunContextWrapper,
    ) -> Result<ModelInputData, AgentsError> {
        data.input.iter_mut().for_each(redact_value);
        Ok(data)
    }
}

/// Appends a fixed line to the system instructions.
struct AppendNoteAfterInstructions(&'static str);

#[async_trait]
impl ModelMiddleware for AppendNoteAfterInstructions {
    fn name(&self) -> &str {
        "add_note"
    }

    async fn prepare(
        &self,
        mut data: ModelInputData,
        _agent: &Agent,
        _context: &RunContextWrapper,
    ) -> Result<ModelInputData, AgentsError> {
        data.instructions = Some(match data.instructions {
            Some(existing) => format!("{existing}\n{}", self.0),
            None => self.0.to_string(),
        });
        Ok(data)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The hooks fire after the middlewares, so the trace records what actually leaves the process.
    let trace = Trace::new();
    let agent = Agent::new("Assistant")
        .instructions("You help users draft short e-mails.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let options = RunOptions::new()
        .config(
            RunConfig::default().with_model(
                ModelOptions::new()
                    // Order matters: each middleware sees the previous one's output.
                    .middleware(RedactEmailsInAnyContentOrText)
                    .middleware(AppendNoteAfterInstructions("Never repeat personal data.")),
            ),
        )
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
