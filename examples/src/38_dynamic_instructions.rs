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

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::{Agent, Model, RunHooks, RunOptions, Runner};

/// What the service knows about the caller.
struct User {
    name: &'static str,
    language: &'static str,
    plan: &'static str,
}

fn support_agent(model: Arc<dyn Model>) -> Agent {
    Agent::new("Support")
        .model(model)
        .model_settings(common::model_settings())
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
    let model: Arc<dyn Model> = common::model()?;
    let trace = Trace::new();
    let agent = support_agent(Arc::clone(&model));

    for user in users {
        let mut options = RunOptions::new().hooks(trace.clone() as Arc<dyn RunHooks>);
        let label = user.as_ref().map_or("no user", |u| u.name);
        if let Some(user) = user {
            options = options.insert_context(user);
        }
        // The trace holds one call per run, so the first call belongs to this run.
        let calls_before = trace.calls().len();
        let result = Runner::run(&agent, "I need help.", options).await?;
        let prompt = trace.calls()[calls_before].instructions.clone();
        print::tag_block(
            label,
            &format!(
                "system prompt: {prompt}\nreply        : {}",
                result.final_output_as_str().unwrap_or_default()
            ),
        );
    }
    Ok(())
}
