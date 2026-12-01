//! Runner and run configuration (Python: `agents.run` / `run_config`).
//!
//! The module is split by concern, and everything public is re-exported here so
//! `crate::run::Thing` keeps working:
//!
//! - [`config`] — `RunConfig`, `RunOptions` and the settings hanging off them
//! - [`errors`] — the `error_handlers` machinery that turns a run-ending error into an output
//! - `tools` — planning and executing the function tools of one turn
//! - `agent_loop` — the agent loop itself

mod agent_loop;
mod as_tool;
pub mod config;
pub mod errors;
mod finalize;
mod hitl;
pub mod options;
pub(crate) mod panic;
mod resolve;
mod session_writer;
pub(crate) mod tools;
mod turn;
mod turn_loop;

pub use config::{
    default_trace_include_sensitive_data, OutputGuardrailBlockedMessage,
    OutputGuardrailBlockedMessageArgs, RunConfig, RunOptions, ToolErrorFormatter,
    ToolErrorFormatterArgs, ToolErrorKind, ToolExecutionConfig, ToolNameCollisionPolicy,
    ToolNotFoundBehavior, DEFAULT_MAX_TURNS, OUTPUT_GUARDRAIL_BLOCKED_TOOL_OUTPUT,
};
pub use errors::{
    RunErrorData, RunErrorHandler, RunErrorHandlerInput, RunErrorHandlerResult, RunErrorHandlers,
    RunHandledError,
};
pub use options::{HandoffOptions, ModelOptions, SessionOptions, ToolOptions, TracingOptions};
pub use resolve::{default_provider, set_default_model_provider_factory};

pub use as_tool::{AgentToolStreamEvent, AgentToolStreamHandler, AsToolConfig};
pub use hitl::ToolResolver;

use std::sync::{Arc, Mutex};

use tokio::sync::mpsc;

use crate::agent::Agent;
use crate::error::{AgentsError, UserError};
use crate::items::InputLike;
use crate::result::{ErrorKind, RunFailure, RunResult, RunResultStreaming, StreamingSnapshot};
use crate::run_state::RunState;
use crate::stream_events::StreamEvent;

use agent_loop::{run_loop, LoopStart};

/// [`Runner::run`] for an agent that is already shared: the agent is wrapped once per run at
/// the public entry, and nested runs (`Agent::as_tool`) reuse their `Arc` instead of copying the
/// agent again for every call.
pub(crate) async fn run_shared(
    starting_agent: Arc<Agent>,
    input: InputLike,
    options: RunOptions,
) -> Result<RunResult, AgentsError> {
    hitl::run_resolving(
        starting_agent,
        LoopStart::Fresh {
            input,
            prepared: None,
        },
        options,
    )
    .await
}

/// Refuse a state that was paused by a different starting agent or agent graph.
fn check_resumable(state: &RunState, starting_agent: &Arc<Agent>) -> Result<(), AgentsError> {
    if state.starting_agent_name != starting_agent.name {
        return Err(UserError::new(format!(
            "RunState starting agent `{}` does not match `{}`",
            state.starting_agent_name, starting_agent.name
        ))
        .into());
    }
    if let Some(saved) = state.agent_graph() {
        let current = resolve::agent_graph_fingerprint(starting_agent);
        if saved != current {
            return Err(UserError::new(format!(
                "RunState was paused with a different agent graph under `{}` (agents, tools or \
                 handoffs changed since the pause: {saved} vs {current}). Resume with the same \
                 agents, or call `RunState::allow_agent_graph_change()` to resume anyway",
                starting_agent.name
            ))
            .into());
        }
    }
    Ok(())
}

/// [`Runner::run_state`] for an agent that is already shared.
pub(crate) async fn run_state_shared(
    starting_agent: Arc<Agent>,
    state: RunState,
    options: RunOptions,
) -> Result<RunResult, AgentsError> {
    check_resumable(&state, &starting_agent)?;
    hitl::run_resolving(
        starting_agent,
        LoopStart::Resume {
            state: Box::new(state),
        },
        options,
    )
    .await
}

/// Facade entry point (Python: `Runner`).
pub struct Runner;

impl Runner {
    /// Run an agent asynchronously (Python: `Runner.run` with string/list input).
    pub async fn run(
        starting_agent: &Agent,
        input: impl Into<InputLike>,
        options: RunOptions,
    ) -> Result<RunResult, AgentsError> {
        run_shared(Arc::new(starting_agent.clone()), input.into(), options).await
    }

    /// Resume a paused run after approve/reject (Python: `Runner.run(agent, state)`).
    pub async fn run_state(
        starting_agent: &Agent,
        state: RunState,
        options: RunOptions,
    ) -> Result<RunResult, AgentsError> {
        run_state_shared(Arc::new(starting_agent.clone()), state, options).await
    }

    /// Run in streaming mode (Python: `Runner.run_streamed`).
    ///
    /// When the run pauses for tool resolution, drain the stream and call
    /// [`RunResultStreaming::to_state`] to resume with [`Self::run_state`] or
    /// [`Self::run_state_streamed`].
    pub fn run_streamed(
        starting_agent: Agent,
        input: impl Into<InputLike>,
        options: RunOptions,
    ) -> RunResultStreaming {
        spawn_streamed(
            Arc::new(starting_agent),
            LoopStart::Fresh {
                input: input.into(),
                prepared: None,
            },
            options,
        )
    }

    /// Resume a paused run in streaming mode (counterpart of [`Self::run_state`]).
    pub fn run_state_streamed(
        starting_agent: Agent,
        state: RunState,
        options: RunOptions,
    ) -> Result<RunResultStreaming, AgentsError> {
        let starting_agent = Arc::new(starting_agent);
        check_resumable(&state, &starting_agent)?;
        Ok(spawn_streamed(
            starting_agent,
            LoopStart::Resume {
                state: Box::new(state),
            },
            options,
        ))
    }

    /// Blocking wrapper (Python: `run_sync` → Rust `run_blocking`, see D-001).
    ///
    /// Works from any thread, with or without a Tokio runtime around it:
    /// - **No runtime** (a plain `fn main`, a worker thread): the run executes on a shared,
    ///   lazily started multi-thread runtime, so no runtime is built per call and HTTP
    ///   connection pools survive between calls.
    /// - **Inside a multi-thread runtime** (for example from a `spawn_blocking` closure or a
    ///   synchronous callback): the run executes on that runtime and the calling worker is
    ///   handed over with `block_in_place`, so it does not panic with "cannot start a runtime
    ///   from within a runtime".
    /// - **Inside a current-thread runtime** (`#[tokio::test]`, `Runtime::new_current_thread`):
    ///   the calling thread cannot be lent out, so the run executes on the shared runtime from a
    ///   helper thread while the caller waits. The caller's runtime is stalled meanwhile; await
    ///   [`Runner::run`] instead when you can.
    ///
    /// Use [`Runner::run_blocking_on`] to choose the runtime yourself.
    pub fn run_blocking(
        starting_agent: &Agent,
        input: impl Into<InputLike>,
        options: RunOptions,
    ) -> Result<RunResult, AgentsError> {
        let input = input.into();
        block_on_any(None, move || Self::run(starting_agent, input, options))?
    }

    /// [`Runner::run_blocking`] on a runtime you provide (it must be a multi-thread runtime,
    /// otherwise nothing would drive it while the caller blocks).
    pub fn run_blocking_on(
        runtime: &tokio::runtime::Handle,
        starting_agent: &Agent,
        input: impl Into<InputLike>,
        options: RunOptions,
    ) -> Result<RunResult, AgentsError> {
        let input = input.into();
        block_on_any(Some(runtime.clone()), move || {
            Self::run(starting_agent, input, options)
        })?
    }
}

fn spawn_streamed(
    starting_agent: Arc<Agent>,
    start: LoopStart,
    options: RunOptions,
) -> RunResultStreaming {
    // The spawned task has no task-locals of its own: settle the runtime here, in the caller's.
    let mut options = options;
    options
        .runtime
        .get_or_insert_with(crate::runtime::Runtime::current);
    let max_turns = options.max_turns;
    // The handle needs the run's token to tell tools about an immediate cancel.
    let cancellation = options
        .cancellation
        .get_or_insert_with(Default::default)
        .clone();
    let (tx, rx) = mpsc::channel(64);
    let snapshot = Arc::new(Mutex::new(StreamingSnapshot {
        current_agent_name: starting_agent.name.clone(),
        ..Default::default()
    }));
    let snap = Arc::clone(&snapshot);
    let task = tokio::spawn(async move {
        // Fail closed rather than ignore the resolver: a streamed run hands its pause back to the
        // caller (drain the stream, then `to_state`), so there is no point to resolve in-process.
        let body = async {
            if options.resolver.is_some() {
                Err(UserError::new(
                    "RunOptions::resolve_with is not supported by streamed runs; resolve \
                     `RunResultStreaming::interruptions` and resume with `run_state_streamed`",
                )
                .into())
            } else {
                run_loop(
                    starting_agent,
                    start,
                    options,
                    Some(tx.clone()),
                    Some(Arc::clone(&snap)),
                )
                .await
            }
        };
        // A panic in the loop must not look like a run that ended normally. Left alone it would
        // unwind this task, drop `tx`, and the consumer would see a closed stream with no error
        // and `is_complete == false`. It becomes an `Internal` error on the stream and snapshot.
        let result =
            match futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(body)).await {
                Ok(result) => result,
                Err(payload) => {
                    let message = panic::panic_message(payload.as_ref());
                    tracing::error!(%message, "streamed run panicked");
                    Err(AgentsError::internal(format!("run panicked: {message}")))
                }
            };
        let terminal: Result<RunResult, RunFailure> = match result {
            Ok(mut r) => {
                let mut s = snap
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                s.is_complete = true;
                // A graceful cancel, or a cancelled token, returns a result without a real final
                // output.
                let stopped_early = s.cancel_after_turn || r.cancelled;
                if stopped_early {
                    s.is_cancelled = true;
                    r.cancelled = true;
                }
                s.final_output = if r.interruptions.is_empty() && !stopped_early {
                    Some(r.final_output.clone())
                } else {
                    None
                };
                s.interruptions = r.interruptions.clone();
                s.paused_state = r.to_state().ok();
                // `StreamingSnapshot`'s own fields stay plain `Vec`s (its polling accessors are
                // unchanged), so this is a real copy — it happens once, at the terminal point,
                // not per turn.
                s.new_items = (*r.new_items).clone();
                s.raw_responses = (*r.raw_responses).clone();
                s.usage = r.usage.clone();
                s.current_agent_name = r.last_agent_name.clone();
                drop(s);
                Ok(r)
            }
            Err(e) => {
                let failure = {
                    let mut s = snap
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    s.error = Some(e.to_string());
                    s.is_complete = true;
                    s.to_failure(ErrorKind::from(&e), e.to_string())
                };
                let _ = tx.send(Err(e)).await;
                Err(failure)
            }
        };
        // Last, so a consumer sees every other event first. A consumer that is gone is no error.
        let _ = tx
            .send(Ok(StreamEvent::RunCompleted(Box::new(terminal))))
            .await;
    });
    RunResultStreaming::new(snapshot, max_turns, rx)
        .with_task(task)
        .with_cancellation(cancellation)
}

/// The runtime behind `run_blocking` when the caller has none of its own (`Runtime::global()`'s).
fn shared_runtime() -> Result<&'static tokio::runtime::Runtime, AgentsError> {
    crate::runtime::Runtime::global().blocking_handle()
}

/// Run a future to completion on the calling thread's behalf, whatever the thread is doing.
///
/// `make` builds the future on the thread that drives it, so the future itself need not be `Send`.
fn block_on_any<R, F, Fut>(
    target: Option<tokio::runtime::Handle>,
    make: F,
) -> Result<R, AgentsError>
where
    R: Send,
    F: FnOnce() -> Fut + Send,
    Fut: std::future::Future<Output = R>,
{
    use tokio::runtime::{Handle, RuntimeFlavor};
    let inside = Handle::try_current().ok();
    let target = match target {
        Some(handle) => {
            if handle.runtime_flavor() != RuntimeFlavor::MultiThread {
                return Err(UserError::new(
                    "run_blocking_on needs a handle to a multi-thread runtime: nothing would \
                     drive a current-thread runtime while this thread blocks",
                )
                .into());
            }
            handle
        }
        None => match &inside {
            Some(current) if current.runtime_flavor() == RuntimeFlavor::MultiThread => {
                current.clone()
            }
            _ => shared_runtime()?.handle().clone(),
        },
    };
    match inside {
        None => Ok(target.block_on(make())),
        Some(current) if current.runtime_flavor() == RuntimeFlavor::MultiThread => {
            Ok(tokio::task::block_in_place(|| target.block_on(make())))
        }
        Some(_) => {
            std::thread::scope(
                |scope| match scope.spawn(|| target.block_on(make())).join() {
                    Ok(value) => Ok(value),
                    Err(panic) => std::panic::resume_unwind(panic),
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use async_trait::async_trait;

    use super::*;
    use crate::lifecycle::{LlmAttempt, RunHooks};
    use crate::{Model, ModelError, ModelRequest, ModelResponse, RunContextWrapper};

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);

    #[async_trait]
    impl RunHooks for Log {
        async fn on_run_start(&self, agent: &Agent, input: &InputLike) {
            let InputLike::Text(text) = input else {
                return;
            };
            self.0
                .lock()
                .unwrap()
                .push(format!("start {} {text}", agent.name));
        }

        async fn on_run_end(&self, _agent: &Agent, outcome: &Result<RunResult, AgentsError>) {
            self.0
                .lock()
                .unwrap()
                .push(format!("end ok={}", outcome.is_ok()));
        }
    }

    #[tokio::test]
    async fn run_hooks_see_the_start_and_the_end_of_a_failed_run() {
        // No model is configured, so the run fails: both boundaries are still reported.
        let log = Arc::new(Log::default());
        let options = RunOptions::new().hooks(log.clone() as Arc<dyn RunHooks>);
        let _ = Runner::run(&Agent::new("A"), "hi", options).await;
        let events = log.0.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["start A hi".to_string(), "end ok=false".to_string()]
        );
    }

    /// Fails the first call with a retryable timeout, succeeds afterwards.
    struct FlakyModel {
        calls: AtomicU32,
    }

    #[async_trait]
    impl Model for FlakyModel {
        async fn get_response(
            &self,
            _request: ModelRequest<'_>,
        ) -> Result<ModelResponse, ModelError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if call == 1 {
                return Err(ModelError::Timeout(crate::error::ModelTimeoutError {
                    timeout_seconds: 1.0,
                }));
            }
            Ok(ModelResponse {
                output: vec![serde_json::json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                })],
                usage: crate::usage::Usage::default(),
                response_id: None,
                request_id: None,
                raw_usage: None,
            })
        }
    }

    #[derive(Default)]
    struct AttemptLog(Mutex<Vec<String>>);

    #[async_trait]
    impl RunHooks for AttemptLog {
        async fn on_llm_attempt(
            &self,
            _context: RunContextWrapper,
            _agent: &Agent,
            attempt: &LlmAttempt<'_>,
            outcome: Result<&ModelResponse, &ModelError>,
        ) {
            self.0
                .lock()
                .unwrap()
                .push(format!("{}:{}", attempt.attempt, outcome.is_ok()));
        }
    }

    #[tokio::test]
    async fn every_attempt_is_reported_with_its_own_outcome() {
        let model: Arc<dyn Model> = Arc::new(FlakyModel {
            calls: AtomicU32::new(0),
        });
        let retry =
            crate::retry::ModelRetrySettings::new(2, crate::retry::retry_policies::network_error());
        let log = Arc::new(AttemptLog::default());
        let agent =
            Agent::new("A")
                .model(model)
                .model_settings(crate::model_settings::ModelSettings {
                    retry: Some(retry),
                    ..Default::default()
                });
        let options = RunOptions::new().hooks(log.clone() as Arc<dyn RunHooks>);
        let result = Runner::run(&agent, "hi", options).await;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(
            log.0.lock().unwrap().clone(),
            vec!["1:false".to_string(), "2:true".to_string()]
        );
    }
}
