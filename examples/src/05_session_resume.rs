//! A session that survives being closed (Rust-only)
//!
//! Shows that history belongs to the storage behind a `Session`, not to the agent or the handle:
//! * Run 1 tells the agent a name, then the handle and agent are dropped (like a service restart).
//! * Run 2 reopens the same storage with a new handle and asks a question only that history can answer.
//!
//! `SESSION_BACKEND` selects the storage: `file` (default), `sqlite`, or `memory`. `memory`
//! reopens empty, so the second answer fails -- the contrast that shows why persistence matters.
//! Other `Session` implementations only need to replace `open`.
//!
//! Observe: The second run prints the stored history first, then answers `Mina`. With
//!   `SESSION_BACKEND=memory` the history is empty and the model cannot answer, which is the
//!   expected contrast.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `SESSION_BACKEND`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example session_resume
//! ```

mod common;

use common::{paths, print};

use std::sync::Arc;

use common::narrator::Narrator;
use opai_agents::{
    Agent, FileSession, InMemorySession, RunOptions, Runner, Session, SqliteSession,
};

const SESSION_ID: &str = "demo";

/// Create the session handle; `clear` keeps file/sqlite backends from replaying an earlier run.
async fn open(backend: &str, clear: bool) -> Result<Arc<dyn Session>, Box<dyn std::error::Error>> {
    let session: Arc<dyn Session> = match backend {
        "file" => FileSession::shared(paths::example_path("agents-sessions")?, SESSION_ID)?,
        "sqlite" => {
            let path = paths::example_path("agents-sessions.db")?;
            SqliteSession::open(SESSION_ID, path)?.shared()
        }
        "memory" => InMemorySession::shared(SESSION_ID),
        other => {
            return Err(
                format!("unknown SESSION_BACKEND `{other}`; use file, sqlite or memory").into(),
            )
        }
    };
    if clear {
        session.clear_session().await?;
    }
    Ok(session)
}

/// One run against the session. The narration hooks print the exchange as it happens.
async fn ask(session: &Arc<dyn Session>, question: &str) -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new(common::SESSION_AGENT_NAME)
        .instructions("Answer in one short sentence, using the conversation so far.")
        .model(common::model()?)
        .model_settings(common::model_settings());
    Runner::run(
        &agent,
        question,
        RunOptions::new()
            .session(Arc::clone(session))
            .hooks(Narrator::new()),
    )
    .await?;
    Ok(())
}

/// Store something in a fresh session. Returning drops the handle and agent, so only the
/// storage survives for `recall_name`.
async fn remember_name(backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    {
        // Clear leftovers so a previous invocation cannot answer for this one.
        let session = open(backend, true).await?;
        ask(&session, "My name is Mina. Remember that.").await?;
    }

    print::tag("note", "Session dropped");

    Ok(())
}

/// Reopen the storage and ask a question only the stored history can answer.
async fn recall_name(backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    // `clear = false`: keeping the history is the point of this step.
    let session = open(backend, false).await?;
    print::history(&session, "note").await?;
    ask(&session, "What is my name?").await?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = std::env::var("SESSION_BACKEND").unwrap_or_else(|_| "file".into());

    remember_name(&backend).await?;
    recall_name(&backend).await?;

    Ok(())
}
