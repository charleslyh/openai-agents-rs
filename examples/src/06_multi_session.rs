//! One database, many sessions (Rust-only)
//!
//! A service rarely has one session; it has one per user, ticket or chat window. This example
//! shows that a `Session` is addressed by an id and one backend hosts many ids side by side:
//! 1. Two users talk in interleaved runs on one SQLite file.
//! 2. Each stored history holds only its own messages.
//! 3. Clearing one id leaves the other untouched.
//! 4. Reopening both and asking the same follow-up: the surviving history answers, the cleared one cannot.
//!
//! `RedisSession` and `PostgresSession` work the same way. The database file is recreated on every run.
//!
//! Observe: After step 2 each history holds only its own user's messages. After step 3 the cleared
//!   user shows 0 stored items and the other still shows items. In step 4 the surviving user is
//!   reminded of their colour and the cleared one is not.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example multi_session
//! ```

mod common;

use common::{paths, print};

use std::path::Path;
use std::sync::Arc;

use common::narrator::Narrator;
use opai_agents::{Agent, RunOptions, Runner, Session, SqliteSession};

/// One user of the shared database: `name` is the session id, `colour` is what it remembers.
struct User {
    name: &'static str,
    colour: &'static str,
}

const USERS: [User; 2] = [
    User {
        name: "alice",
        colour: "teal",
    },
    User {
        name: "bob",
        colour: "orange",
    },
];

/// The id cleared in step 3; step 4 still asks it, to show a cleared history has nothing to answer from.
const CLEARED_USER: &str = "bob";

/// What a request handler does per user: open that user's session in the shared database.
fn session_for(path: &Path, user: &str) -> Result<Arc<dyn Session>, Box<dyn std::error::Error>> {
    Ok(SqliteSession::open(user, path)?.shared())
}

/// One run against one session. The narration hooks print the exchange as it happens.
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

/// Steps 1-2: tell each user its colour, then ask each one again in a second pass.
async fn run_interleaved(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    print::note("interleaved sessions");
    for User { name, colour } in USERS {
        let session = session_for(path, name)?;
        let message = format!("I am {name}. My favourite colour is {colour}.");
        print::note(name);
        ask(&session, &message).await?;
    }
    for user in USERS {
        let session = session_for(path, user.name)?;
        print::note(user.name);
        ask(&session, "What is my favourite colour?").await?;
    }
    Ok(())
}

/// Proof for step 2: no messages crossed over between ids.
async fn show_histories(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    print::note("what each session holds (only its own messages)");
    for user in USERS {
        print::history(&session_for(path, user.name)?, user.name).await?;
    }
    Ok(())
}

/// Step 3: clearing one id leaves the other id's stored items untouched.
async fn clear_one_session(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    print::note(&format!(
        "clear {CLEARED_USER}'s session; the other session is untouched"
    ));
    session_for(path, CLEARED_USER)?.clear_session().await?;
    let mut lines = Vec::new();
    for user in USERS {
        let items = session_for(path, user.name)?.get_items(None).await?.len();
        lines.push(format!("{}: {items} stored items", user.name));
    }
    print::note(&lines.join("\n"));
    Ok(())
}

/// Step 4: reopen every id — including the cleared one — and ask the same follow-up.
async fn reopen_sessions(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ids: Vec<&str> = USERS.iter().map(|user| user.name).collect();
    print::note(&format!("reopen {} from the file", ids.join(" and ")));
    for user in ids {
        let session = session_for(path, user)?;
        print::note(user);
        ask(&session, "Remind me: what did I tell you about myself?").await?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = paths::fresh_example_file("agents-multi-session.db")?;
    print::note(&format!("one database shared by {} sessions", USERS.len()));

    run_interleaved(&path).await?;
    show_histories(&path).await?;
    clear_one_session(&path).await?;
    reopen_sessions(&path).await?;

    Ok(())
}
