//! Shared `RunState` resolve loop for the HITL examples (not part of the SDK).
//!
//! `RunState` + `Runner::run_state` is the one supported way to resolve a paused tool call;
//! this just removes the repeated `while Interrupted { to_state; resolve; run_state }` from
//! every example file. It is not exported, has no API stability and no persistence of its
//! own — a run that must outlive the process still goes through `RunStateStore` by hand
//! (see `27_run_state_store.rs`).

use opai_agents::{Agent, AgentsError, RunOptions, RunResult, RunStatus, Runner};

/// Resolve every pending call with `decide`, resuming until the run is no longer paused.
///
/// `decide` is asked once per pending [`opai_agents::ToolInterruptionItem`] and returns the
/// [`opai_agents::ToolResolution`] to apply via `RunState::resolve`.
pub async fn resolve_until_done(
    agent: &Agent,
    mut result: RunResult,
    options: &RunOptions,
    mut decide: impl FnMut(&opai_agents::ToolInterruptionItem) -> opai_agents::ToolResolution,
) -> Result<RunResult, AgentsError> {
    while result.status() == RunStatus::Interrupted {
        let mut state = result.to_state()?;
        for item in result.interruptions.clone() {
            let resolution = decide(&item);
            state.resolve(&item, resolution);
        }
        result = Runner::run_state(agent, state, options.clone()).await?;
    }
    Ok(result)
}
