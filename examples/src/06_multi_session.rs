//! One database, many sessions (Rust-only)
//!
//! A service rarely has one session: it has one per user, per ticket, per chat window.
//! A `Session` is addressed by an id, and a backend can host any number of ids side by side.
//! `SqliteSession` does it in one database file: every session shares the file and its tables, and
//! the id keeps their histories apart. (`RedisSession` and `PostgresSession` work the same way:
//! one server, many ids.)
//!
//! Two users share one file, recreated at the start of every run. `session_for(path, user)`
//! opens one handle per id; interleaved runs leave each history with only its own messages, and
//! clearing one id leaves the other untouched. Reopening then asks both ids the same follow-up:
//! the surviving history can answer it, the cleared one has nothing to answer from.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example multi_session
//! ```
//!
//! Without `OPENAI_API_KEY` the offline model gives fixed replies; the stored histories and item
//! counts still show the isolation. Use a real key to see only the surviving session answer.

mod common;

use common::{paths, print};

use std::path::Path;
use std::sync::Arc;

use opai_agents::{Session, SqliteSession};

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

/// The id cleared in step 3; step 4 asks it too, to show what a cleared history cannot answer.
const CLEARED_USER: &str = "bob";

/// What a request handler does per user: open that user's session in the shared database.
fn session_for(path: &Path, user: &str) -> Result<Arc<dyn Session>, Box<dyn std::error::Error>> {
    Ok(SqliteSession::open(user, path)?.shared())
}

/// Steps 1-2: tell each user its colour, then ask each one again in a second pass.
async fn run_interleaved(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    print::note("interleaved sessions");
    for User { name, colour } in USERS {
        let session = session_for(path, name)?;
        let message = format!("I am {name}. My favourite colour is {colour}.");
        print::note(name);
        common::chat::run(&session, &message).await?;
    }
    for user in USERS {
        let session = session_for(path, user.name)?;
        print::note(user.name);
        common::chat::run(&session, "What is my favourite colour?").await?;
    }
    Ok(())
}

/// Step 2 proof: print each stored history to show that no messages crossed over.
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
        common::chat::run(&session, "Remind me: what did I tell you about myself?").await?;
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
