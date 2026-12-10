//! Agents as tools: how a sub-agent gets its dependencies
//!
//! By default a nested run (`Agent::as_tool`) inherits the outer run's context
//! (`RunOptions::context`), so a sub-agent's tools see the same dependencies with no plumbing.
//! Two `AsToolConfig` settings override that:
//!
//! * Default: inherits the outer run's context.
//! * `inherit_context(false)`: isolated, sees no context at all.
//! * `context(other_value)`: sees exactly that value instead, regardless of the outer run's.
//!
//! One tool (`hub_status`) is reused by three sub-agents that differ only in this one setting, so
//! the only thing that changes between them is which `Hub` (if any) their tool call reports.
//!
//! Observe: `trusted` reports the outer run's hub id, `sandboxed` reports none, `explicit` reports
//! the different id it was given. The lead agent never sees any `Hub` itself; only the sub-agents'
//! tools do.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example agents_as_tools_context
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Agent, AsToolConfig, FunctionTool, Model, RunOptions, Runner};

/// The dependency being shared, isolated or overridden. `id` is all the example needs to tell
/// which `Hub` (if any) a sub-agent's tool call saw.
struct Hub {
    id: &'static str,
}

/// Reports which `Hub` this agent's run can see, if any. Every sub-agent below mounts the same
/// tool; only how each is wired to the context differs.
fn hub_status_tool() -> FunctionTool {
    FunctionTool::typed(
        "hub_status",
        "Report which hub, if any, is visible to this agent.",
        |ctx, ()| async move {
            Ok(serde_json::json!(match ctx.context::<Hub>() {
                Some(hub) => format!("hub: {}", hub.id),
                None => "no hub".to_string(),
            }))
        },
    )
}

fn sub_agent(name: &str, model: &Arc<dyn Model>) -> Agent {
    Agent::new(name)
        .instructions("Call hub_status once and report exactly what it says.")
        .model(Arc::clone(model))
        .model_settings(common::model_settings())
        .tools(vec![hub_status_tool()])
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    let trusted = sub_agent("trusted", &model);
    let sandboxed = sub_agent("sandboxed", &model);
    let explicit = sub_agent("explicit", &model);

    let lead = Agent::new("lead")
        .instructions(
            "Call trusted, sandboxed and explicit, each once, then report all three results.",
        )
        .model(model)
        .model_settings(common::model_settings())
        .tools(vec![
            // Default: inherits the lead's context, so its tool sees the outer run's Hub.
            trusted.as_tool(AsToolConfig::default()),
            // Isolated: no context at all, so its tool sees no Hub.
            sandboxed.as_tool(AsToolConfig::default().inherit_context(false)),
            // Explicit: sees exactly this Hub, regardless of the outer run's.
            explicit.as_tool(AsToolConfig::default().context(Hub { id: "explicit-hub" })),
        ]);

    // The outer run's own context; `trusted` inherits it, the other two do not.
    let options = RunOptions::new().insert_context(Hub { id: "outer-hub" });

    let input = "Check all three and report what each one sees.";
    print::user(input);
    let result = Runner::run(&lead, input, options).await?;
    print::run_items(&result);
    Ok(())
}
