//! One database, many sessions (Rust-only)
//!
//! A service rarely has one session: it has one per user, per ticket, per chat window.
//! A `Session` is addressed by an id, and a backend can host any number of ids side by side.
//! `SqliteSession` does it in one database file: every session shares the file and its tables, and
//! the id keeps their histories apart. (`RedisSession` and `PostgresSession` work the same way:
//! one server, many ids.)
//!
//! The example hosts three users in one file and shows what that means in practice:
//!
//! 1. **One handle per id.** `session_for(user)` is all a request handler needs: open the id,
//!    run, let go.
//! 2. **No crosstalk.** The runs of the three users are interleaved, yet each session ends up
//!    holding only its own messages (printed from the stored history, so it shows even offline).
//! 3. **Independent lifecycle.** Clearing one session leaves the others untouched.
//! 4. **Reopen from the file.** The surviving sessions continue from their own history; a
//!    real model answers each user from what that user said.
//!
//! `DB_PATH` chooses the file (default `/tmp/agents-multi-session.db`).
//!
//! ```bash
//! cargo run -p opai-agents-examples --example multi_session
//! ```
//!
//! Without `OPENAI_API_KEY` the offline model gives fixed replies; the histories printed after
//! each step still show the isolation. Use a real key to see the answers differ.

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Session, SqliteSession};

/// One user of the shared database: `name` is the session id, `colour` is what it remembers.
struct User {
    name: &'static str,
    colour: &'static str,
}

const USERS: [User; 3] = [
    User {
        name: "alice",
        colour: "teal",
    },
    User {
        name: "bob",
        colour: "orange",
    },
    User {
        name: "carol",
        colour: "green",
    },
];

/// The id cleared in step 3; every other id survives and is reopened in step 4.
const CLEARED_USER: &str = "bob";

/// What a request handler does per user: open that user's session in the shared database.
fn session_for(path: &str, user: &str) -> Result<Arc<dyn Session>, Box<dyn std::error::Error>> {
    Ok(SqliteSession::open(user, path)?.shared())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("DB_PATH").unwrap_or_else(|_| "/tmp/agents-multi-session.db".into());
    print::note(&format!("one database: {path}"));

    clear_sessions(&path).await?;
    run_interleaved(&path).await?;
    show_histories(&path).await?;
    clear_one_session(&path).await?;
    reopen_survivors(&path).await?;

    Ok(())
}

/// Start from empty histories so an earlier invocation cannot leak into this one.
async fn clear_sessions(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    for user in USERS {
        session_for(path, user.name)?.clear_session().await?;
    }
    Ok(())
}

/// Steps 1-2: tell each user its colour, then ask each one again in a second pass.
async fn run_interleaved(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    print::note("interleaved sessions");
    for User { name, colour } in USERS {
        let session = session_for(path, name)?;
        let message = format!("I am {name}. My favourite colour is {colour}.");
        print::note(name);
        common::chat::ask(&session, &message).await?;
    }
    for user in USERS {
        let session = session_for(path, user.name)?;
        print::note(user.name);
        common::chat::ask(&session, "What is my favourite colour?").await?;
    }
    Ok(())
}

/// Step 2 proof: print each stored history to show that no messages crossed over.
async fn show_histories(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    print::note("what each session holds (only its own messages)");
    for user in USERS {
        print::history(&session_for(path, user.name)?, user.name).await?;
    }
    Ok(())
}

/// Step 3: clearing one id leaves the other ids' stored items untouched.
async fn clear_one_session(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    print::note(&format!(
        "clear {CLEARED_USER}'s session; the others are untouched"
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

/// Step 4: reopen every id that survived step 3 and continue from its own history.
async fn reopen_survivors(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let survivors: Vec<&str> = USERS
        .iter()
        .filter(|user| user.name != CLEARED_USER)
        .map(|user| user.name)
        .collect();
    print::note(&format!("reopen {} from the file", survivors.join(" and ")));
    for user in survivors {
        let session = session_for(path, user)?;
        print::note(user);
        common::chat::ask(&session, "Remind me: what did I tell you about myself?").await?;
    }
    Ok(())
}
