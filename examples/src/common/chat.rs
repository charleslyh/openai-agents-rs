//! One run against a session, shared by the session examples.
//!
//! The examples differ in *which* session they use and *how many*; the run itself (build an
//! agent, run it with the session, print the exchange) is the same, so it lives here.
//!
//! `REASONING=1` asks the model to think before answering (off by default). `REASONING_EFFORT`
//! picks the effort (`low` | `medium` | `high`, default `high`). The offline model ignores the
//! setting, so an example still runs without a key.

use std::sync::Arc;

use opai_agents::{
    Agent, Reasoning, ReasoningEffort, ReasoningSummary, RunOptions, Runner, Session,
};

use super::print;

/// A fresh agent. Nothing about it is stored: the history lives in the session, so a new
/// agent given the same session continues the same session.
pub fn agent() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new(super::SESSION_AGENT_NAME)
        .instructions("Answer in one short sentence, using the conversation so far.")
        .model(super::model_or_offline()?))
}

/// Run `question` through a new agent that uses `session`, and print the whole run.
///
/// The session supplies the earlier items as model input and receives this run's items when the
/// run ends. The question is echoed before the model responds, then every item of the run goes
/// through the shared writer, so reasoning is printed too. An example that wants a heading
/// prints its own note.
pub async fn run(
    session: &Arc<dyn Session>,
    question: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut printer = print::Printer::new("");
    printer.user(question)?;
    let mut options = RunOptions::new().session(Arc::clone(session));
    if let Some(reasoning) = reasoning_from_env() {
        options = options.reasoning(reasoning);
    }
    let result = Runner::run(&agent()?, question, options).await?;
    printer.agent(result.last_agent_name.as_str())?;
    print::write_run_items(&mut printer, &result)?;
    Ok(())
}

/// `REASONING=1` opts in; unset or any other value leaves reasoning off.
fn reasoning_from_env() -> Option<Reasoning> {
    reasoning(
        std::env::var("REASONING").ok().as_deref(),
        std::env::var("REASONING_EFFORT").ok().as_deref(),
    )
}

fn reasoning(enabled: Option<&str>, effort: Option<&str>) -> Option<Reasoning> {
    if !enabled.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        return None;
    }
    Some(
        Reasoning::effort(ReasoningEffort::from(effort.unwrap_or("high")))
            .with_summary(ReasoningSummary::Auto),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_is_off_unless_switched_on() {
        assert!(reasoning(None, None).is_none());
        assert!(reasoning(Some("0"), Some("low")).is_none());
        assert!(reasoning(Some(""), None).is_none());
    }

    #[test]
    fn reasoning_uses_the_requested_effort() {
        let low = reasoning(Some("1"), Some("low")).unwrap();
        assert_eq!(low.effort, Some(ReasoningEffort::Low));
        assert_eq!(low.summary, Some(ReasoningSummary::Auto));

        let default = reasoning(Some("true"), None).unwrap();
        assert_eq!(default.effort, Some(ReasoningEffort::High));
    }
}
