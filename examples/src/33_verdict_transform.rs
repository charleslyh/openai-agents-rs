//! Guardrail verdicts: redact instead of refuse (Rust-only)
//!
//! Shows a guardrail that rewrites instead of blocking. Besides `pass` and `trip`, a Rust
//! guardrail can return `Verdict::Transform`, so the run continues with rewritten content:
//! * The model receives the redacted text, not the original.
//! * The session stores the redacted text too, which the example checks at the end.
//!
//! Observe: The text the model received, and the stored session item, both contain the redacted
//!   form. Seeing the original number in either means the transform did not apply.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example verdict_transform
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::prelude::*;
use opai_agents::{InMemorySession, Session};

/// Replace anything that looks like a payment card number.
fn redact(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut digits = 0usize;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            digits += 1;
        } else if ch == ' ' || ch == '-' {
            // Runs of digits separated only by spaces or dashes count as one number.
        } else {
            digits = 0;
        }
        out.push(if digits >= 4 { '•' } else { ch });
    }
    out
}

/// An input guardrail that rewrites the user's text before the model sees it. Only guardrails
/// built with `run_in_parallel(false)` may transform: a parallel one runs while the model is
/// already reading the original.
fn redactor() -> InputGuardrail {
    input_guardrail("redact-card", |_ctx, _agent, input| async move {
        let text = match &input {
            InputLike::Text(text) => text.clone(),
            InputLike::Items(items) => serde_json::to_string(items).unwrap_or_default(),
        };
        let redacted = redact(&text);
        if redacted == text {
            GuardrailFunctionOutput::pass(serde_json::Value::Null)
        } else {
            // Carry on, but with this text instead of the original.
            GuardrailFunctionOutput::transform(redacted)
        }
    })
    .run_in_parallel(false)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The session is only here to show that what gets *stored* is redacted too.
    let session = Arc::new(InMemorySession::new("verdict-transform"));
    let agent = Agent::new("Billing")
        .instructions("Repeat the card number back to the user.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        // Blocking (not parallel) is required: the rewrite must finish before the model call.
        .input_guardrails(vec![redactor()]);

    let input = "My card is 4111 1111 1111 1111, please confirm it.";
    print::user(input);
    let result = Runner::run(&agent, input, RunOptions::new().session(session.clone())).await?;

    print::run_items(&result);

    // Input is saved only after blocking guardrails run, so the stored copy is the redacted one.
    let stored = serde_json::to_string(&session.get_items(None).await?)?;
    print::note(&format!("session: {stored}"));
    assert!(
        !stored.contains("4111 1111"),
        "the card number must not be stored"
    );
    Ok(())
}
