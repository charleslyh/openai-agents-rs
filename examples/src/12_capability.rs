//! Named capabilities: a bundle of tools, instructions and guardrails under one name (X-007)
//!
//! A `Capability` contributes parts to an agent: tools, an instruction paragraph, input/output
//! guardrails, default model settings and required extension types. Mounting one is the same as
//! handing over its parts by hand - both agents below behave identically.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example capability
//! ```

mod common;

use std::sync::Arc;

use opai_agents::prelude::*;
use opai_agents::{Capability, CapabilityParts, FunctionTool};

/// A named bundle: two tools, a paragraph of instructions and an output guardrail.
// A capability packages everything one feature needs, so an agent gets all of it with one
// `.capability(..)` call instead of wiring tools, prompt text and guardrails separately.
struct MathCapability;

impl Capability for MathCapability {
    fn name(&self) -> &str {
        "math"
    }

    // `parts` lists what the capability contributes. The agent merges them into its own tools,
    // instructions and guardrails when the capability is mounted.
    fn parts(&self) -> CapabilityParts {
        CapabilityParts::new()
            .tools(vec![
                FunctionTool::constant("add", "Add two numbers", "0"),
                FunctionTool::constant("multiply", "Multiply two numbers", "0"),
            ])
            .instructions("Answer with a number only.")
            // A check on the agent's final output. `fail` makes the run return an error instead of
            // the answer.
            .output_guardrail(output_guardrail(
                "numeric",
                |_ctx, _agent, output| async move {
                    let text = output.as_str().unwrap_or_default().trim().to_string();
                    if text.chars().all(|c| c.is_ascii_digit() || c == '.') {
                        GuardrailFunctionOutput::pass(serde_json::Value::Null)
                    } else {
                        GuardrailFunctionOutput::fail("not a number", Severity::Medium)
                    }
                },
            ))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    // Mounted as a bundle.
    let with_capability = Agent::new("Support")
        .instructions("You are a helpful assistant.")
        .model(Arc::clone(&model))
        .capability(MathCapability);

    // The same parts, handed over by hand. This is what `.capability(..)` saves you from writing:
    // the instructions are appended, the tools and guardrails are added to the agent's own.
    let by_hand = Agent::new("Support")
        .instructions(format!(
            "You are a helpful assistant.\n\n{}",
            MathCapability.parts().instructions.unwrap_or_default()
        ))
        .model(Arc::clone(&model))
        .tools(MathCapability.parts().tools.clone())
        .output_guardrails(MathCapability.parts().output_guardrails.clone());

    let input = "What is 6 times 7?";
    common::fmt::print_user(input);
    for (label, agent) in [("mounted", &with_capability), ("by hand", &by_hand)] {
        common::fmt::print_note(label);
        match Runner::run(agent, input, RunOptions::new()).await {
            Ok(result) => common::fmt::print_final_output(
                "Support",
                result.final_output_as_str().unwrap_or_default(),
            ),
            Err(e) => common::fmt::print_note(&e.to_string()),
        }
    }
    Ok(())
}
