//! A session that survives being closed (Rust-only)
//!
//! A `Session` is where history lives. The agent keeps nothing: every run loads the stored
//! history into the model input and appends its own items when it ends. So a session can be
//! stopped and picked up again by building a *new* session handle on the same storage, and a *new*
//! agent, which is also what a restart of your service looks like.
//!
//! The example walks through the whole life of one session:
//!
//! 1. **Create** a session on a backend and an agent that uses it.
//! 2. **Talk**: two runs, the second relying on the first.
//! 3. **Terminate**: drop the session handle and the agent. Only the storage is left.
//! 4. **Reopen**: a new handle on the same storage. The stored history is printed, then a question
//!    that only the earlier runs can answer; a real model replies with the name and the colour.
//!
//! The backend is the one function `open` below, picked with `SESSION_BACKEND`:
//!
//! * `file` (default): a JSONL file per session in `SESSION_DIR` (default
//!   `/tmp/agents-sessions`). `FileSession`.
//! * `sqlite`: rows in a SQLite database at `DB_PATH` (default `/tmp/agents-sessions.db`).
//!   `SqliteSession`.
//! * `memory`: `InMemorySession`, which lives and dies with the process. Reopening gives an empty
//!   history, and the example shows exactly that, as the contrast with the other two.
//!
//! `RedisSession` and `PostgresSession` (facade features `redis` and `postgres`) implement the same
//! trait, so they replace `open` and nothing else. They need a server, so this example does not
//! run them.
//!
//! The example clears the stored session at the start, so every invocation shows the same four
//! steps regardless of what an earlier run left in `/tmp`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example session_resume
//! SESSION_BACKEND=sqlite cargo run -p opai-agents-examples --example session_resume
//! SESSION_BACKEND=memory cargo run -p opai-agents-examples --example session_resume
//! ```
//!
//! Without `OPENAI_API_KEY` the offline model answers with a fixed message: the history is still
//! stored and printed on reopen, but the reply cannot show memory. Use a real key to see it.

mod common;

use std::sync::Arc;

use opai_agents::{FileSession, InMemorySession, Session, SqliteSession};

const SESSION_ID: &str = "demo";

/// Create the session handle and describe where it lives.
/// The only backend-specific code in this example.
fn open(backend: &str) -> Result<(Arc<dyn Session>, String), Box<dyn std::error::Error>> {
    Ok(match backend {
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
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = std::env::var("SESSION_BACKEND").unwrap_or_else(|_| "file".into());

    // Create the session and give something to agent to remember.
    {
        let (session, description) = open(&backend)?;
        // A fixed example needs a fixed starting point: file/sqlite backends otherwise keep
        // whatever a previous invocation stored.
        session.clear_session().await?;
        common::print::note(&format!("{description}\nsession"));
        common::chat::ask(&session, "run 1", "My name is Mina. Remember that.").await?;
        common::chat::ask(&session, "run 2", "My favourite colour is teal.").await?;
        common::print::history(&session, "stored").await?;
    }

    // Reopen the same session by creating a new handle on the same storage.
    let (session, description) = open(&backend)?;
    common::print::note(&format!(
        "terminate: session handle and agent dropped\nreopen\n{description}"
    ));
    common::print::history(&session, "restored").await?;

    // Ask a question that only the earlier runs can answer.
    common::chat::ask(
        &session,
        "run 3",
        "What is my name and my favourite colour?",
    )
    .await?;

    common::print::history(&session, "after").await?;

    Ok(())
}
