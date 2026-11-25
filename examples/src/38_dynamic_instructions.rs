//! Instructions generated per run
//!
//! A fixed `instructions("...")` string is the same for everyone. `dynamic_instructions` takes a
//! function of the run context and the agent, called at the start of each model turn, so one
//! agent definition serves every user: their name, language, plan, or whatever your service knows
//! and the model should act on.
//!
//! The context is a value you pass with `RunOptions::context`; the model never sees it, only the
//! prompt text built from it. Keep secrets out of the prompt text for the same reason you would
//! keep them out of a log: whatever the function returns is sent to the provider.
//!
//! The example prints the exact system prompt each run sent, next to the model's reply.
//!
//! Observe: For each user, the printed system prompt differs (name, language or plan filled in)
//!   while the agent is the same, and the reply follows that prompt.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example dynamic_instructions
//! ```

mod common;

use common::print;
use common::spy::Spy;

use std::sync::Arc;

use opai_agents::{Agent, Model, RunOptions, Runner};

/// What the service knows about the caller.
struct User {
    name: &'static str,
    language: &'static str,
    plan: &'static str,
}

fn support_agent(model: Arc<dyn Model>) -> Agent {
    Agent::new("Support")
        .model(model)
        .dynamic_instructions(|ctx, agent| {
            // Called with the run context and the agent; here it is the user passed to the run.
            let prompt = match ctx.context::<User>() {
                Some(user) => {
                    let mut prompt = format!(
                        "You are {}, a support agent. You are talking to {}. Reply in {}.",
                        agent.name, user.name, user.language
                    );
                    if user.plan == "enterprise" {
                        prompt.push_str(" This customer has priority support: offer a call.");
                    }
                    prompt
                }
                None => format!(
                    "You are {}, a support agent. Ask who you are talking to.",
                    agent.name
                ),
            };
            async move { prompt }
        })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let users = [
        Some(User {
            name: "Mina",
            language: "Korean",
            plan: "free",
        }),
        Some(User {
            name: "Jonas",
            language: "German",
            plan: "enterprise",
        }),
        None,
    ];

    // One agent serves every user; only the `RunOptions` differ.
    let spy = Spy::new(common::model()?);
    let agent = support_agent(Arc::clone(&spy) as Arc<dyn Model>);

    for (i, user) in users.into_iter().enumerate() {
        let mut options = RunOptions::new();
        let label = user.as_ref().map_or("no user", |u| u.name);
        if let Some(user) = user {
            options = options.context(user);
        }
        let result = Runner::run(&agent, "I need help.", options).await?;
        print::tag_block(
            label,
            &format!(
                "system prompt: {}\nreply        : {}",
                spy.calls()[i].instructions,
                result.final_output_as_str().unwrap_or_default()
            ),
        );
    }
    Ok(())
}
