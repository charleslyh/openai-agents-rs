//! Tool middleware: wrap a tool call (Rust-only)
//!
//! A `ToolMiddleware` sits around a tool's body: it sees the call's arguments, decides whether
//! to run the body via `next`, and may answer without calling it at all. `RunHooks` can only
//! observe; middleware can change what runs.
//!
//! A scripted model calls `get_weather` twice with the same arguments. The first call reaches
//! the tool; the second is served from the middleware's cache, so the tool runs once. No API
//! key is needed.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_middleware
//! ```

mod common;

use common::print;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{
    function_tool, Agent, AgentsError, NextTool, RunOptions, Runner, ToolContext, ToolMiddleware,
    ToolOutput,
};
use serde_json::{json, Value};

/// Answers repeat calls from the first result, without running the tool again.
struct Cache(Mutex<HashMap<String, Value>>);

#[async_trait]
impl ToolMiddleware for Cache {
    async fn handle(&self, ctx: ToolContext, next: NextTool) -> Result<ToolOutput, AgentsError> {
        let key = ctx.tool_arguments.clone();
        if let Some(cached) = self.0.lock().expect("cache").get(&key).cloned() {
            return Ok(ToolOutput::output(json!({
                "weather": cached,
                "cached": true
            })));
        }
        let out = next(ctx).await?;
        if let Some(value) = out.value() {
            self.0.lock().expect("cache").insert(key, value.clone());
        }
        Ok(out)
    }
}

/// Get the weather for a city.
#[function_tool]
async fn get_weather(city: String) -> String {
    format!("sunny in {city}")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call(
            "get_weather",
            r#"{"city":"Paris"}"#,
            "c1",
        )),
        ModelStep::from(ItemHelpers::function_tool_call(
            "get_weather",
            r#"{"city":"Paris"}"#,
            "c2",
        )),
        ModelStep::from(ItemHelpers::text_message("Both calls are answered.")),
    ]));

    let tool = get_weather().with_middleware(Cache(Mutex::new(HashMap::new())));
    let agent = Agent::new("Assistant").model(model).tools(vec![tool]);

    let input = "What is the weather in Paris?";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
