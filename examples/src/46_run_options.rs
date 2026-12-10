//! Per-run options: one agent, different behavior each run
//!
//! An agent is usually built once and run many times by callers with different needs: one wants
//! deterministic, cheap answers, another needs resilience against a flaky provider, another needs a
//! hard stop on a run that keeps calling tools instead of finishing. `Agent` carries the defaults;
//! `RunOptions` decides them per run, and what the run sets wins over what the agent set.
//!
//! The same agent below runs twice with different options, and `on_llm_attempt` reports the
//! `ModelSettings` each run actually sent -- so the override is visible, not something you have to
//! take on faith or verify by editing the code.
//!
//! * `options.model_settings = Some(ModelSettings { temperature: Some(0.2), ..Default::default() })` overrides the agent's
//!   model settings for this run; use `..Default::default()` for fields you are not setting.
//! * `.max_turns(..)` is a safety net against a run that never finishes (an agent that keeps
//!   calling tools instead of answering). It is not a model setting and has no `tune` shortcut.
//!
//! Observe: Two blocks, one per run. The same agent reports `temperature=0.9` on the default run and
//!   `temperature=0.2 max_tokens=64` on the second, with `max_turns=2` in effect for it.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example run_options
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::{
    retry_policies, Agent, ModelRetrySettings, ModelSettings, RunHooks, RunOptions, Runner,
};

/// Answer briefly; the temperature is the agent's default, and one run overrides it.
fn assistant() -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(ModelSettings {
            temperature: Some(0.9),
            ..common::model_settings()
        }))
}

/// Run the same agent with `options` and report the settings that run actually sent.
async fn report(
    title: &str,
    agent: &Agent,
    options: RunOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let trace = Trace::new();
    let input = "Hello!";
    print::user(input);
    Runner::run(
        agent,
        input,
        options.hooks(Arc::clone(&trace) as Arc<dyn RunHooks>),
    )
    .await?;

    let sent: Vec<String> = trace
        .calls()
        .iter()
        .map(|call| describe(&call.settings))
        .collect();
    print::tag_block(title, &sent.join("\n"));
    Ok(())
}

/// The settings a call carried, as one line.
fn describe(settings: &ModelSettings) -> String {
    let temperature = settings
        .temperature
        .map_or("unset".to_string(), |t| t.to_string());
    let max_tokens = settings
        .max_tokens
        .map_or("unset".to_string(), |t| t.to_string());
    let retry = if settings.retry.is_some() {
        "network errors, 2 attempts"
    } else {
        "unset"
    };
    format!("temperature={temperature} max_tokens={max_tokens} retry={retry}")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = assistant()?;

    // The agent's own settings; nothing overridden.
    report("run 1: agent defaults", &agent, RunOptions::new()).await?;

    // The same agent, decided differently for this run only.
    let tuned = {
        // Overrides the agent's temperature for this run, caps the answer,
        // and limits retries to network errors only.
        let mut o = RunOptions::new().max_turns(2);
        o.model_settings = Some(ModelSettings {
            temperature: Some(0.2),
            max_tokens: Some(64),
            retry: Some(ModelRetrySettings::new(2, retry_policies::network_error())),
            ..Default::default()
        });
        o
    };
    report("run 2: this run's options", &agent, tuned).await?;

    Ok(())
}
