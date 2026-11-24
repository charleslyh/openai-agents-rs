//! Capability: one bundle of abilities, shared by several agents (Rust-only)
//!
//! A `Capability` packages tools and instructions under one name. Mount the same capability on
//! several agents and each of them gets the whole bundle, without wiring it up again.
//!
//! Two agents with different jobs both mount `math`. Each is asked a different question, and each
//! lists the tools it received from the capability before it answers.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example capability
//! ```

mod common;

use common::print;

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
    let model = common::model()?;

    let tutor = Agent::new("Tutor")
        .instructions("You are a maths tutor.")
        .model(model.clone())
        .capability(MathCapability);

    let cashier = Agent::new("Cashier")
        .instructions("You are a cashier.")
        .model(model)
        .capability(MathCapability);

    ask(&tutor, "What is 6 times 7?").await?;
    ask(&cashier, "What is 19 plus 23?").await?;
    Ok(())
}
