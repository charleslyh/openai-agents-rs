//! Tool timeout
//!
//! Web demo checklist: "Tool timeout".
//!
//! `slow_report` outlives its 1 s limit. With `ToolTimeoutBehavior::ErrorAsResult` (the
//! default) the timeout is handed to the model as the tool result and the run goes on; with
//! `RaiseException` the run fails with `AgentsError::ToolTimeout`. Set `TOOL_TIMEOUT_RAISE=1`
//! to try the second one.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tool_timeout
//! TOOL_TIMEOUT_RAISE=1 cargo run -p opai-agents-examples --example tool_timeout
//! ```

mod common;

use common::print;

use std::time::Duration;

use opai_agents::{Agent, AgentsError, FunctionTool, RunOptions, Runner, ToolTimeoutBehavior};
use serde_json::json;

fn slow_report(behavior: ToolTimeoutBehavior) -> FunctionTool {
    // `()` means no parameters: the SDK advertises an empty object schema and ignores the
    // `{}` (or empty string) a model sends for a parameterless call.
    FunctionTool::typed(
        "slow_report",
        "Build the quarterly report (takes a long time)",
        |_ctx, ()| async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(json!("report ready"))
        },
    )
    // A hanging tool would hang the whole run; the timeout (in seconds) cuts it off.
    .with_timeout(1.0)
    // The behavior decides what happens next (see the module docs).
    .with_timeout_behavior(behavior)
}

/// `TOOL_TIMEOUT_RAISE=1` opts into `RaiseException`; unset or any other value keeps the
/// default `ErrorAsResult`.
fn timeout_behavior(raise: Option<&str>) -> ToolTimeoutBehavior {
    if raise.is_some_and(|v| v == "1") {
        ToolTimeoutBehavior::RaiseException
    } else {
        ToolTimeoutBehavior::ErrorAsResult
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let behavior = timeout_behavior(std::env::var("TOOL_TIMEOUT_RAISE").ok().as_deref());
    let agent = Agent::new("Ops")
        .instructions("Use slow_report to build reports. If it times out, say so.")
        .model(common::model()?)
        .tools(vec![slow_report(behavior)]);

    let input = "Build the quarterly report.";
    print::user(input);
    match Runner::run(&agent, input, RunOptions::default()).await {
        Ok(result) => print::run_items(&result),
        // Only reachable with `RaiseException`; match the variant to handle it separately.
        Err(AgentsError::ToolTimeout(e)) => {
            print::note(&format!("run aborted by tool timeout: {e}"))
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_raise_1_aborts_the_run() {
        assert_eq!(timeout_behavior(None), ToolTimeoutBehavior::ErrorAsResult);
        for value in ["", "0", "true", "1 "] {
            assert_eq!(
                timeout_behavior(Some(value)),
                ToolTimeoutBehavior::ErrorAsResult,
                "{value:?}"
            );
        }
        assert_eq!(
            timeout_behavior(Some("1")),
            ToolTimeoutBehavior::RaiseException
        );
    }
}
