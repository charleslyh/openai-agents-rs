//! Memory across runs
//!
//! Shows how an agent remembers earlier runs: history lives in a `Session`, not in the agent.
//! Passing the same session to each run is the whole mechanism; the second question only works
//! because the first exchange was stored.
//!
//! Observe: The second answer says teal. Remove the `.session(..)` line and it no longer knows,
//!   which shows the memory comes from the session alone.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example memory
//! ```

mod common;

use std::sync::Arc;

use common::print;
use opai_agents::{Agent, InMemorySession, RunOptions, Runner, Session};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // In-memory storage is enough to show the idea; it is lost when the program exits
    // (see `05_session_resume` for storage that outlives the process).
    let session: Arc<dyn Session> = InMemorySession::shared("memory-demo");

    for input in [
        "My favourite colour is teal. Remember that.",
        "What is my favourite colour?",
    ] {
        print::user(input);

        // Reusing one session handle is what links the runs together.
        let result = Runner::run(
            &agent,
            input,
            RunOptions::new().session(Arc::clone(&session)),
        )
        .await?;

        print::run_items(&result);
    }
    Ok(())
}
