//! One run against a session, shared by the session examples.
//!
//! The examples differ in *which* session they use and *how many*; the run itself (build an
//! agent, run it with the session, print the exchange) is the same, so it lives here.

use std::sync::Arc;

use opai_agents::{Agent, RunOptions, Runner, Session};
use serde_json::Value;

use super::print;

/// A fresh agent. Nothing about it is stored: the history lives in the session, so a new
/// agent given the same session continues the same session.
pub fn agent() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new("Assistant")
        .instructions("Answer in one short sentence, using the conversation so far.")
        .model(super::model_or_offline()?))
}

/// Send `question` through a new agent that uses `session`, and print both sides.
///
/// The session supplies the earlier items as model input and receives this run's items when the run ends.
pub async fn ask(
    session: &Arc<dyn Session>,
    label: &str,
    question: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut printer = print::Printer::new("");
    printer.note(label)?;
    printer.user(question)?;
    let result = Runner::run(
        &agent()?,
        question,
        RunOptions::new().session(Arc::clone(session)),
    )
    .await?;
    printer.agent(result.last_agent_name.as_str())?;
    printer.text(result.final_output_as_str().unwrap_or_default())?;
    Ok(())
}

/// Print what a session holds: one line per stored item.
///
/// Reading the history back is how to see that a session was restored even when the model
/// is the offline one and its replies say nothing about memory.
pub async fn show_history(
    session: &Arc<dyn Session>,
    label: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let items = session.get_items(None).await?;
    let mut lines = vec![format!("{label}: {} stored items", items.len())];
    for item in &items {
        let (role, text) = describe(item);
        // Reasoning items carry no text; a bare "reasoning:" line only adds noise.
        if !text.is_empty() {
            lines.push(format!("{role}: {text}"));
        }
    }
    let mut printer = print::Printer::new("");
    printer.note(&lines.join("\n"))?;
    Ok(())
}

/// The role (or item type) and the text of one stored item.
fn describe(item: &Value) -> (String, String) {
    let role = item["role"]
        .as_str()
        .or_else(|| item["type"].as_str())
        .unwrap_or("?")
        .to_string();
    let text = match &item["content"] {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    (role, text)
}
