//! A session that survives being closed (Rust-only)
//!
//! History lives in the `Session`, not the agent: drop the handle, build a new one on the same
//! storage, and a new agent picks up where the last run left off -- the same as a service restart.
//!
//! This example tells the agent a name, drops the handle, then reopens the storage and asks a
//! question only that history can answer. `open(backend, clear)` picks the backend with
//! `SESSION_BACKEND` (`file` default, `sqlite`, `memory`) and clears history only on the first
//! call; `memory` reopens empty, showing the contrast. Other `Session` implementations only
//! replace `open`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example session_resume
//! ```
//!
//! Set `SESSION_BACKEND=sqlite` or `memory` to switch backends.
//!
//! Without `OPENAI_API_KEY` the offline model cannot show memory, but history is still stored and
//! printed on reopen.

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{FileSession, InMemorySession, Session, SqliteSession};

const SESSION_ID: &str = "demo";

/// Create the session handle and describe where it lives.
///
/// The only backend-specific code in this example, plus the one place that clears storage:
/// `clear` keeps file/sqlite backends from replaying whatever a previous invocation left behind.
async fn open(
    backend: &str,
    clear: bool,
) -> Result<(Arc<dyn Session>, String), Box<dyn std::error::Error>> {
    let (session, description): (Arc<dyn Session>, String) = match backend {
        "file" => {
            let dir =
                std::env::var("SESSION_DIR").unwrap_or_else(|_| "/tmp/agents-sessions".into());
            let description = format!("backend: file, history in {dir}/{SESSION_ID}.jsonl");
            (FileSession::shared(dir, SESSION_ID)?, description)
        }
        "sqlite" => {
            let path =
                std::env::var("DB_PATH").unwrap_or_else(|_| "/tmp/agents-sessions.db".into());
            let description =
                format!("backend: sqlite, database {path}, session id `{SESSION_ID}`");
            (SqliteSession::open(SESSION_ID, path)?.shared(), description)
        }
        "memory" => (
            InMemorySession::shared(SESSION_ID),
            "backend: memory, gone when this handle is dropped".to_string(),
        ),
        other => {
            return Err(
                format!("unknown SESSION_BACKEND `{other}`; use file, sqlite or memory").into(),
            )
        }
    };
    if clear {
        session.clear_session().await?;
    }
    Ok((session, description))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = std::env::var("SESSION_BACKEND").unwrap_or_else(|_| "file".into());

    remember_name(&backend).await?;
    recall_name(&backend).await?;

    Ok(())
}

/// Steps 1-2: a fresh handle, an agent, and something for it to remember.
///
/// Returning drops the handle and the agent; only the storage survives, which is what the next
/// function reopens.
async fn remember_name(backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Fresh start: clear whatever a previous invocation stored.
    let (session, description) = open(backend, true).await?;
    print::note(&format!("{description}\nsession"));
    common::chat::ask(&session, "My name is Mina. Remember that.").await?;
    print::history(&session, "stored").await?;
    Ok(())
}

/// Steps 3-4: terminate and reopen, then ask a question only the stored history can answer.
async fn recall_name(backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Reopen: keep the stored history.
    let (session, description) = open(backend, false).await?;
    print::note(&format!(
        "terminate: session handle and agent dropped\nreopen\n{description}"
    ));
    print::history(&session, "restored").await?;
    common::chat::ask(&session, "What is my name?").await?;
    print::history(&session, "after").await?;
    Ok(())
}
