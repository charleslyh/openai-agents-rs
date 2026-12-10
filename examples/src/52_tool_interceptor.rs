//! Tool middleware: wrap a tool call (Rust-only)
//!
//! A `ToolInterceptor` sits around a tool's body: it sees the call's arguments, decides whether
//! to run the body via `next`, and may answer without calling it at all. `RunHooks` can only
//! observe; middleware can change what runs.
//!
//! Here the middleware caches `get_weather`: the first call for a city reaches the tool, a repeat
//! with the same arguments is answered from the cache (`"cached": true`) without running it.
//!
//! The cache key here is only the tool's arguments (the city), in one process-wide map -- it does
//! not include anything from `ctx`. That is fine for this stateless, non-sensitive example, but
//! copy it into a multi-tenant tool (one process serving many users/orgs) and every tenant now
//! reads every other tenant's cached results. Fold the relevant identity out of `ctx` into the key
//! wherever a cache could cross a boundary that matters.
//!
//! Observe: On a repeated city the second `get_weather` output carries `"cached": true` and the
//!   tool body did not run. Different cities each reach the tool.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_interceptor
//! ```

mod common;

use common::print;

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;
use opai_agents::{
    function_tool, Agent, AgentsError, NextTool, RunOptions, Runner, ToolContext, ToolInterceptor,
    ToolOutput,
};
use serde_json::{json, Value};

/// Answers repeat calls from the first result, without running the tool again.
struct Cache(Mutex<HashMap<String, Value>>);

#[async_trait]
impl ToolInterceptor for Cache {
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
    let tool = get_weather().with_interceptor(Cache(Mutex::new(HashMap::new())));
    let agent = Agent::new("Assistant")
        .instructions(
            "Call get_weather for Paris and wait for the result. Then call get_weather for \
             Paris once more to double-check, and report both results.",
        )
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![tool]);

    let input = "What is the weather in Paris?";
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::default()).await?;
    print::run_items(&result);
    Ok(())
}
