//! One run against a session, shared by the session examples.
//!
//! The examples differ in *which* session they use and *how many*; the run itself (build an
//! agent, run it with the session, print the exchange) is the same, so it lives here.

use std::sync::Arc;

use opai_agents::{Agent, RunOptions, Runner, Session};

use super::print;

/// A fresh agent. Nothing about it is stored: the history lives in the session, so a new
/// agent given the same session continues the same session.
pub fn agent() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new(super::SESSION_AGENT_NAME)
        .instructions("Answer in one short sentence, using the conversation so far.")
        .model(super::model_or_offline()?))
}

/// Send `question` through a new agent that uses `session`, and print the whole run.
///
/// The session supplies the earlier items as model input and receives this run's items when the
/// run ends. The question is echoed before the model responds, then every item of the run goes
/// through the shared writer, so reasoning is printed too. An example that wants a heading
/// prints its own note.
pub async fn ask(
    session: &Arc<dyn Session>,
    question: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut printer = print::Printer::new("");
    printer.user(question)?;
    let result = Runner::run(
        &agent()?,
        question,
        RunOptions::new().session(Arc::clone(session)),
    )
    .await?;
    printer.agent(result.last_agent_name.as_str())?;
    print::write_run_items(&mut printer, &result)?;
    Ok(())
}
