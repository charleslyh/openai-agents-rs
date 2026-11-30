//! Tool output guardrail
//!
//! Shows how to keep sensitive data out of the conversation even when a tool legitimately fetches it.
//! `pii-redactor` runs after `lookup_customer` and replaces emails and phone numbers in the result
//! *before* the model reads it, so the model cannot repeat what it never saw.
//!
//! The tool returns the real record and the prompt asks for an exact quote on purpose: without the
//! guardrail the e-mail and phone number would appear in the answer.
//!
//! Observe: The tool output and the final answer contain redaction placeholders instead of the
//!   e-mail and phone number. Seeing the real values anywhere means the guardrail did not run.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_output_guardrail
//! ```

mod common;

use common::print;

use opai_agents::{
    Agent, FunctionTool, RunOptions, Runner, ToolGuardrailFunctionOutput, ToolOutputGuardrail,
};
use serde_json::{json, Value};

// Redaction happens on the tool result, so the original never enters the conversation.
fn pii_redactor() -> ToolOutputGuardrail {
    ToolOutputGuardrail::new("pii-redactor", |data| async move {
        let text = match &data.output {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let mut changed = false;
        let redacted: Vec<String> = text
            .split(' ')
            .map(|word| {
                if word.contains('@') {
                    changed = true;
                    "[email]".to_string()
                } else if word.chars().filter(char::is_ascii_digit).count() >= 7 {
                    changed = true;
                    "[phone]".to_string()
                } else {
                    word.to_string()
                }
            })
            .collect();
        // `reject_content` swaps in the redacted text; `allow` would pass the original through.
        if changed {
            print::note("pii-redactor redacted the tool result");
            ToolGuardrailFunctionOutput::reject_content(
                redacted.join(" "),
                json!({"redacted": true}),
            )
        } else {
            ToolGuardrailFunctionOutput::allow(json!({"redacted": false}))
        }
    })
}

/// The tool's arguments; `FunctionTool::typed` turns the derive into the schema and parses them.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct LookupArgs {
    /// The customer to look up.
    name: String,
}

fn lookup_customer() -> FunctionTool {
    FunctionTool::typed(
        "lookup_customer",
        "Look up a customer's billing record by name",
        |_ctx, LookupArgs { name }| async move {
            let _ = name;
            Ok(json!(
                "Customer Alice: plan Pro, balance 0 USD, email alice@example.com, phone +14155550123"
            ))
        },
    )
    // The tool returns the PII untouched; the guardrail is the only protection.
    .with_tool_output_guardrails(vec![pii_redactor()])
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Billing")
        // Asks for an exact quote on purpose, to make a leak visible.
        .instructions("Use lookup_customer and quote the record exactly as the tool returned it.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![lookup_customer()]);

    let input = "Look up the customer record for Alice and quote it exactly.";
    print::user(input);
    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    print::note(&format!(
        "tool output guardrail results: {}",
        result.tool_output_guardrail_results.len()
    ));
    Ok(())
}
