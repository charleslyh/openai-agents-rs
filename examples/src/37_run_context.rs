//! Run context
//!
//! Shows how to pass your own per-run data (the user, a tenant, a database handle) to tools:
//! * `RunOptions::context` carries a value through the run; a tool reads it with
//!   `ctx.run_context.context::<T>()`.
//! * The model never sees it, only what a tool returns, so the same agent can serve every tenant.
//!
//! Observe: The tool answer names the tenant that was passed in `RunOptions`, although the model
//!   was never told it. Change the tenant in the options and the answer changes with it.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example run_context
//! ```

mod common;

use common::print;

use opai_agents::{Agent, FunctionTool, RunOptions, Runner};

/// The user context carried through the run.
// Not sent to the model: only what a tool returns is.
struct Tenant {
    id: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `()` declares no parameters: the tenant comes from the context, not from the model.
    let tool = FunctionTool::typed(
        "tenant_id",
        "Return the current tenant id from the run context.",
        |ctx, ()| async move {
            // An `Option`: nothing guarantees this run was started with a `Tenant`.
            let id = ctx
                .run_context
                .context::<Tenant>()
                .map(|t| t.id.clone())
                .unwrap_or_else(|| "unknown".into());
            Ok(serde_json::json!(id))
        },
    );

    let agent = Agent::new("Assistant")
        .instructions("Answer briefly. Use tenant_id for questions about the current tenant.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![tool]);

    // Per run, so one agent serves every tenant.
    let options = RunOptions::new().context(Tenant { id: "acme".into() });

    let input = "Which tenant am I?";
    print::user(input);
    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);
    Ok(())
}
