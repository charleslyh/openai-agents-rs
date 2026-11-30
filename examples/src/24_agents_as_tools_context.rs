//! Agents as tools: the nested run shares the outer run's context
//!
//! Shows how a sub-agent gets its dependencies:
//! * By default the nested run inherits the outer run's context (`RunOptions::context` / `with`),
//!   so the sub-agent's tools use the same dependencies (a hub client, a tenant) with no plumbing.
//! * `AsToolConfig::inherit_context(false)` isolates a sub-agent that must not hold the dependency.
//! * `AsToolConfig::context(..)` gives it a different one instead.
//!
//! Observe: The desk agent's tool finds the `DeskHub` and answers; the isolated director's tool
//!   does not find it and reports that. The difference between the two is the point.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example agents_as_tools_context
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{Agent, AsToolConfig, FunctionTool, RunOptions, Runner};

/// A dependency of the desk: a client for some hub service. It holds a credential, so the
/// example never prints it.
struct DeskHub {
    base_url: String,
    #[allow(dead_code)]
    token: String,
}

impl DeskHub {
    /// Stand-in for an authenticated HTTP call.
    fn scene_list(&self) -> Vec<&'static str> {
        let _ = &self.base_url;
        vec!["intro", "chase", "finale"]
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = common::model()?;

    // The tool reads `DeskHub` from the context; the agent does not say where it comes from.
    let list_scenes = FunctionTool::typed(
        "list_scenes",
        "List the scenes of the current project from the hub.",
        |ctx, ()| async move {
            let hub = ctx.require::<DeskHub>()?;
            Ok(serde_json::json!(hub.scene_list()))
        },
    );
    let director = Agent::new("director")
        .instructions("You are the 3D director. Use list_scenes to answer questions about scenes.")
        .model(Arc::clone(&model))
        .model_settings(common::model_settings())
        .tools(vec![list_scenes]);

    // A sub-agent that must not reach the hub: its tool asks for it and finds nothing.
    let probe = FunctionTool::typed(
        "hub_status",
        "Report whether the hub is available to you.",
        |ctx, ()| async move {
            let available = ctx.context::<DeskHub>().is_some();
            Ok(serde_json::json!(if available {
                "hub available"
            } else {
                "no hub: this agent runs without the desk's context"
            }))
        },
    );
    let researcher = Agent::new("researcher")
        .instructions("You research on your own. Call hub_status once and report what it says.")
        .model(Arc::clone(&model))
        .model_settings(common::model_settings())
        .tools(vec![probe]);

    let desk = Agent::new("desk")
        .instructions(
            "You are the desk. Delegate scene questions to director_delegate, and ask \
             sandboxed_researcher to report on its hub access. Then summarize both answers.",
        )
        .model(model)
        .model_settings(common::model_settings())
        .tools(vec![
            // Default: inherits the desk's context. The director's tool finds the `DeskHub`.
            director.as_tool(AsToolConfig {
                name: Some("director_delegate".into()),
                description: Some("Ask the 3D director about the project's scenes".into()),
                ..Default::default()
            }),
            // Isolated: this agent must not hold the hub's credential. Use `.context(other_value)`
            // to hand it a different dependency instead.
            researcher.as_tool(
                AsToolConfig {
                    name: Some("sandboxed_researcher".into()),
                    description: Some("Research without access to the desk's services".into()),
                    ..Default::default()
                }
                .inherit_context(false),
            ),
        ]);

    // The context is supplied once, on the outer run.
    let options = RunOptions::new().context(DeskHub {
        base_url: "https://hub.example.com".into(),
        token: "not-a-real-token".into(),
    });

    let input = "Which scenes does the project have, and can the researcher see the hub?";
    print::user(input);
    let result = Runner::run(&desk, input, options).await?;
    print::run_items(&result);
    Ok(())
}
