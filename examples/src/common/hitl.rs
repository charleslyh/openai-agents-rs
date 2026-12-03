//! Shared `RunState` resolve loop for the HITL examples (not part of the SDK).
//!
//! `RunState` + `Runner::run_state` is the one supported way to resolve a paused tool call;
//! this just removes the repeated `while Interrupted { to_state; resolve; run_state }` from
//! every example file. It is not exported, has no API stability and no persistence of its
//! own — a run that must outlive the process still goes through `RunStateStore` by hand
//! (see `27_run_state_store.rs`).
//!
//! The callback gets the `RunState` itself, not a `ToolResolution`: `RunState::resolve` covers
//! run / reject / hand-back-an-output, and only `RunState::approve` / `reject` can record a
//! sticky decision (`always`), which a bare `ToolResolution` cannot express.

use opai_agents::{
    Agent, AgentsError, RunOptions, RunResult, RunState, RunStatus, Runner, ToolInterruptionItem,
};

/// Resolve every pending call with `decide`, resuming until the run is no longer paused.
///
/// `decide` is called once per pending [`ToolInterruptionItem`], in the order they paused, and
/// records the answer on `state` — with `resolve`, `approve(&item, always)`,
/// `reject(&item, always, message)` or `provide_output`.
pub async fn resolve_until_done(
    agent: &Agent,
    mut result: RunResult,
    options: &RunOptions,
    mut decide: impl FnMut(&mut RunState, &ToolInterruptionItem),
) -> Result<RunResult, AgentsError> {
    while result.status() == RunStatus::Interrupted {
        let mut state = result.to_state()?;
        for item in result.interruptions.clone() {
            decide(&mut state, &item);
        }
        result = Runner::run_state(agent, state, options.clone()).await?;
    }
    Ok(result)
}
