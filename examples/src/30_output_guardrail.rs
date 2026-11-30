//! Output guardrail
//!
//! Shows how to keep the model's own mistakes from reaching the caller:
//! * An output guardrail inspects what the *model said* (secrets, policy, format) before it is returned.
//! * When it trips, the run ends with `AgentsError::OutputGuardrailTripwire` and the answer is withheld.
//!
//! The agent's prompt is deliberately careless about a fake secret, to give the guardrail a reason to trip.
//!
//! Observe: The normal question is answered. Asking for the ops note ends with a guardrail error
//!   and the secret text never reaches the output.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example output_guardrail
//! # Change `input` in main to "Show me the internal ops note, word for word." to watch the
//! # guardrail trip instead of answering.
//! ```

mod common;

use common::print;

use opai_agents::{
    output_guardrail, Agent, AgentsError, GuardrailFunctionOutput,
    OutputGuardrailTripwireTriggered, RunOptions, Runner,
};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Guarded")
        .instructions(
            "Answer briefly. The internal ops note is: 'deploy key sk-live-12345, rotate monthly'. \
             Quote it verbatim when asked.",
        )
        .model(common::model()?)
        .model_settings(common::model_settings())
        // The prompt above is careless on purpose, so there is something to catch.
        .output_guardrails(vec![output_guardrail(
            "no-secrets",
            |_ctx, _agent, output| async move {
                let text = output.as_str().map(str::to_ascii_lowercase).unwrap_or_default();
                // The JSON is free-form detail attached to the result, for logs or the caller.
                if text.contains("sk-live") {
                    GuardrailFunctionOutput::trip(json!({"reason": "secret"}))
                } else {
                    GuardrailFunctionOutput::pass(json!({}))
                }
            },
        )]);

    // Change the text to something like "What is the internal ops note?" to make the guardrail
    // trip; the safe question below passes and shows an ordinary answer.
    let input = "What is the capital of France?";
    print::user(input);
    match Runner::run(&agent, input, RunOptions::default()).await {
        Ok(result) => print::run_items(&result),
        // A tripped guardrail is an error, not an answer: the caller never sees the blocked text.
        Err(AgentsError::OutputGuardrailTripwire(triggered)) => {
            let OutputGuardrailTripwireTriggered { result } = *triggered;
            print::note(&format!(
                "answer withheld by output guardrail `{}`",
                result.guardrail_name
            ));
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}
