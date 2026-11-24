//! Capability: one bundle of abilities, shared by several agents (Rust-only)
//!
//! A `Capability` packages tools and instructions under one name. Mount the same capability on
//! several agents and each of them gets the whole bundle, without wiring it up again.
//!
//! Two agents with different jobs both mount `math`. The model is scripted, so each run is
//! repeatable and needs no key: each agent is asked a different question and answers it with a
//! tool that came from the capability.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example capability
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{function_tool, Agent, Capability, CapabilityParts, RunOptions, Runner};

/// Add two numbers.
#[function_tool]
async fn add(a: f64, b: f64) -> f64 {
    a + b
}

/// Multiply two numbers.
#[function_tool]
async fn multiply(a: f64, b: f64) -> f64 {
    a * b
}

/// The bundle: two tools and the instruction that goes with them.
struct MathCapability;

impl Capability for MathCapability {
    fn name(&self) -> &str {
        "math"
    }

    fn parts(&self) -> CapabilityParts {
        CapabilityParts::new()
            .instructions("Use the math tools for any arithmetic.")
            .tools(vec![add(), multiply()])
    }
}

/// A model that calls `tool` once, then gives `answer`.
fn scripted(tool: &str, arguments: &str, answer: &str) -> Arc<ScriptedModel> {
    Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call(tool, arguments, "c1")),
        ModelStep::from(ItemHelpers::text_message(answer)),
    ]))
}

async fn ask(agent: &Agent, input: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tools: Vec<&str> = agent.local_tools().map(|t| t.name.as_str()).collect();
    print::note(&format!("{} has tools {tools:?}", agent.name));
    print::user(input);
    let result = Runner::run(agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tutor = Agent::new("Tutor")
        .instructions("You are a maths tutor.")
        .model(scripted("multiply", r#"{"a":6,"b":7}"#, "6 times 7 is 42."))
        .capability(MathCapability);

    let cashier = Agent::new("Cashier")
        .instructions("You are a cashier.")
        .model(scripted("add", r#"{"a":19,"b":23}"#, "The total is 42."))
        .capability(MathCapability);

    ask(&tutor, "What is 6 times 7?").await?;
    ask(&cashier, "What is 19 plus 23?").await?;
    Ok(())
}
