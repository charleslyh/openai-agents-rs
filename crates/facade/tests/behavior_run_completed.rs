//! Rust-only (X-027): the last event of a streamed run, `StreamEvent::RunCompleted`.
//!
//! A consumer that only reads the event stream learns here how the run ended, where the answer came
//! from and what it cost. Each test names one way a run can end and pins what the event says.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{
    handoff, output_guardrail, Agent, AgentsError, CancelMode, ErrorKind, FinalOutput,
    FunctionTool, GuardrailFunctionOutput, Handoff, Model, ModelError, ModelRequest, ModelResponse,
    OutputGuardrail, OutputOrigin, RunEnd, RunOptions, RunSummary, Runner, StreamEvent,
    ToolUseBehavior, ToolsToFinalOutputResult,
};
use serde_json::json;

/// Everything a streamed run sent: its events in order, the errors among them, and the terminal
/// event, which must be the last thing sent.
struct Sent {
    events: Vec<StreamEvent>,
    errors: Vec<AgentsError>,
}

impl Sent {
    fn summary(&self) -> &RunSummary {
        match self.events.last() {
            Some(StreamEvent::RunCompleted(summary)) => summary,
            other => panic!("the last event must be RunCompleted, got {other:?}"),
        }
    }

    fn completed(&self) -> &FinalOutput {
        match &self.summary().end {
            RunEnd::Completed(output) => output,
            other => panic!("expected a completed run, got {other:?}"),
        }
    }

    fn terminal_events(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, StreamEvent::RunCompleted(_)))
            .count()
    }
}

async fn drain(streamed: &mut opai_agents::RunResultStreaming) -> Sent {
    let mut sent = Sent {
        events: Vec::new(),
        errors: Vec::new(),
    };
    let all = async {
        while let Some(next) = streamed.next_event().await {
            match next {
                Ok(event) => sent.events.push(event),
                Err(error) => sent.errors.push(error),
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(5), all)
        .await
        .expect("the stream must end");
    sent
}

async fn run(agent: Agent) -> Sent {
    let mut streamed = Runner::run_streamed(agent, "go", RunOptions::default());
    drain(&mut streamed).await
}

fn text(reply: &str) -> Arc<ScriptedModel> {
    Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::text_message(reply),
    )]))
}

fn call_then_text(name: &str) -> Arc<ScriptedModel> {
    Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call(name, "{}", "c1")),
        ModelStep::from(ItemHelpers::text_message("done")),
    ]))
}

#[tokio::test]
async fn a_model_answer_completes_with_the_message_as_its_origin() {
    let sent = run(Agent::new("a").model(text("hello"))).await;

    let output = sent.completed();
    assert_eq!(output.value, json!("hello"));
    assert_eq!(output.origin, OutputOrigin::Message);
    assert_eq!(output.rewritten_by, None);
    assert_eq!(sent.terminal_events(), 1);
    assert!(sent.errors.is_empty());
    assert_eq!(sent.summary().end.name(), "completed");
}

/// A returned run and a streamed run of the same script are described by the same `RunSummary`.
#[tokio::test]
async fn a_returned_result_summarises_itself_like_the_stream_does() {
    let make = || {
        Agent::new("a")
            .model(call_then_text("echo"))
            .tools(vec![FunctionTool::constant("echo", "e", "ok")])
            .tool_use_behavior(ToolUseBehavior::StopOnFirstTool)
    };
    let returned = Runner::run(&make(), "go", RunOptions::default())
        .await
        .unwrap()
        .summary();
    let streamed = run(make()).await;
    let streamed = streamed.summary();

    assert_eq!(returned.end.name(), streamed.end.name());
    assert_eq!(returned.turns, streamed.turns);
    assert_eq!(returned.last_agent_name, streamed.last_agent_name);
    assert_eq!(returned.usage.requests, streamed.usage.requests);
    match (&returned.end, &streamed.end) {
        (RunEnd::Completed(a), RunEnd::Completed(b)) => {
            assert_eq!(a.value, b.value);
            assert!(matches!(a.origin, OutputOrigin::ToolResults { .. }));
            assert_eq!(a.origin, b.origin);
        }
        other => panic!("expected both completed, got {other:?}"),
    }
}

#[tokio::test]
async fn the_summary_carries_usage_the_agent_the_turns_and_the_response_id() {
    let agent = Agent::new("a")
        .model(call_then_text("echo"))
        .tools(vec![FunctionTool::constant("echo", "e", "ok")]);
    let mut streamed = Runner::run_streamed(agent, "go", RunOptions::default());
    let sent = drain(&mut streamed).await;

    let summary = sent.summary();
    assert_eq!(summary.last_agent_name, "a");
    assert_eq!(
        summary.turns, 2,
        "one turn for the call, one for the answer"
    );
    let snapshot = streamed.snapshot.lock().unwrap();
    assert_eq!(summary.usage.requests, snapshot.usage.requests);
    assert_eq!(summary.usage.requests, 2);
    assert_eq!(
        summary.last_response_id,
        snapshot
            .raw_responses
            .last()
            .and_then(|r| r.response_id.clone())
    );
}

#[tokio::test]
async fn stopping_on_the_first_tool_names_the_call_whose_result_is_the_answer() {
    let agent = Agent::new("a")
        .model(call_then_text("echo"))
        .tools(vec![FunctionTool::constant("echo", "e", "ok")])
        .tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    let sent = run(agent).await;

    let output = sent.completed();
    assert_eq!(output.value, json!("ok"));
    assert_eq!(
        output.origin,
        OutputOrigin::ToolResults {
            call_ids: vec!["c1".to_string()]
        }
    );
    // The answer is in no message event: the origin is how a consumer knows.
    assert!(!sent.events.iter().any(|e| matches!(
        e,
        StreamEvent::RunItem {
            name: opai_agents::RunItemStreamName::MessageOutputCreated,
            ..
        }
    )));
}

#[tokio::test]
async fn stopping_at_a_named_tool_names_that_tools_call() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(vec![
        ItemHelpers::function_tool_call("lookup", "{}", "c1"),
        ItemHelpers::function_tool_call("submit", "{}", "c2"),
    ])]));
    let agent = Agent::new("a")
        .model(model)
        .tools(vec![
            FunctionTool::constant("lookup", "l", "found"),
            FunctionTool::constant("submit", "s", "42"),
        ])
        .tool_use_behavior(ToolUseBehavior::StopAtTools {
            stop_at_tool_names: vec!["submit".to_string()],
        });
    let sent = run(agent).await;

    let output = sent.completed();
    assert_eq!(output.value, json!("42"));
    assert_eq!(
        output.origin,
        OutputOrigin::ToolResults {
            call_ids: vec!["c2".to_string()]
        }
    );
}

#[tokio::test]
async fn a_custom_behavior_computes_the_answer_and_names_no_call() {
    let agent = Agent::new("a")
        .model(call_then_text("echo"))
        .tools(vec![FunctionTool::constant("echo", "e", "ok")])
        .tool_use_behavior(ToolUseBehavior::Custom(Arc::new(|_ctx, _results| {
            ToolsToFinalOutputResult::final_output(json!({"summary": "computed"}))
        })));
    let sent = run(agent).await;

    let output = sent.completed();
    // Without an `output_type` a tool-made output is text, as in the baseline.
    assert_eq!(output.value, json!(r#"{"summary":"computed"}"#));
    assert_eq!(
        output.origin,
        OutputOrigin::ToolResults {
            call_ids: Vec::new()
        }
    );
}

#[tokio::test]
async fn a_transform_names_the_guardrail_and_the_value_is_the_rewritten_one() {
    let guard = output_guardrail("redact", |_ctx, _agent, output| async move {
        GuardrailFunctionOutput::transform(
            output
                .as_str()
                .unwrap_or_default()
                .replace("secret", "[redacted]"),
        )
    });
    let agent = Agent::new("a")
        .model(text("the secret"))
        .output_guardrails(vec![guard]);
    let sent = run(agent).await;

    let output = sent.completed();
    assert_eq!(output.value, json!("the [redacted]"));
    assert_eq!(output.rewritten_by.as_deref(), Some("redact"));
    assert_eq!(output.origin, OutputOrigin::Message);
    // The streamed message is the text the model wrote: that is the difference `rewritten_by`
    // tells the consumer about.
    let streamed_text = sent.events.iter().find_map(|event| match event {
        StreamEvent::RunItem {
            item: opai_agents::RunItem::Message(message),
            ..
        } => Some(serde_json::to_string(&message.raw_item).unwrap()),
        _ => None,
    });
    assert!(streamed_text.is_some_and(|t| t.contains("the secret")));
}

#[tokio::test]
async fn a_tripped_output_guardrail_fails_with_the_guardrail_kind() {
    let trip = OutputGuardrail::new("g", |_ctx, _agent, _out| async {
        GuardrailFunctionOutput::trip(json!("details"))
    });
    let agent = Agent::new("a")
        .model(text("anything"))
        .output_guardrails(vec![trip]);
    let sent = run(agent).await;

    assert!(matches!(
        sent.errors.as_slice(),
        [AgentsError::OutputGuardrailTripwire(_)]
    ));
    match &sent.summary().end {
        RunEnd::Failed(failure) => assert_eq!(failure.kind, ErrorKind::Guardrail),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[tokio::test]
async fn exceeding_the_turn_limit_fails_with_the_max_turns_kind() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c1")),
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c2")),
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c3")),
    ]));
    let agent = Agent::new("a")
        .model(model)
        .tools(vec![FunctionTool::constant("echo", "e", "ok")]);
    let mut options = RunOptions::default();
    options.max_turns = Some(2);
    let mut streamed = Runner::run_streamed(agent, "go", options);
    let sent = drain(&mut streamed).await;

    assert!(matches!(sent.errors.as_slice(), [AgentsError::MaxTurns(_)]));
    match &sent.summary().end {
        RunEnd::Failed(failure) => {
            assert_eq!(failure.kind, ErrorKind::MaxTurns);
            assert!(failure.message.contains('2'), "{}", failure.message);
        }
        other => panic!("expected a failure, got {other:?}"),
    }
}

/// A model that fails, to reach the `Other` kind.
struct Broken;

#[async_trait]
impl Model for Broken {
    async fn get_response(&self, _request: ModelRequest<'_>) -> Result<ModelResponse, ModelError> {
        Err(ModelError::Script("the provider is down".to_string()))
    }
}

#[tokio::test]
async fn any_other_error_fails_with_the_other_kind_after_the_error_itself() {
    let sent = run(Agent::new("a").model(Arc::new(Broken))).await;

    assert_eq!(sent.errors.len(), 1, "the error is still sent");
    match &sent.summary().end {
        RunEnd::Failed(failure) => {
            assert_eq!(failure.kind, ErrorKind::Other);
            assert!(failure.message.contains("provider is down"));
        }
        other => panic!("expected a failure, got {other:?}"),
    }
    assert_eq!(sent.terminal_events(), 1);
}

/// A model whose call panics.
struct Panics;

#[async_trait]
impl Model for Panics {
    async fn get_response(&self, _request: ModelRequest<'_>) -> Result<ModelResponse, ModelError> {
        panic!("model exploded");
    }
}

#[tokio::test]
async fn a_panic_still_ends_with_a_failed_terminal_event() {
    let sent = run(Agent::new("a").model(Arc::new(Panics))).await;

    assert!(matches!(
        sent.errors.as_slice(),
        [AgentsError::Internal { .. }]
    ));
    match &sent.summary().end {
        RunEnd::Failed(failure) => {
            assert_eq!(failure.kind, ErrorKind::Other);
            assert!(failure.message.contains("model exploded"));
        }
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[tokio::test]
async fn after_a_handoff_the_summary_names_the_agent_that_finished() {
    let specialist = Agent::new("Specialist").model(text("specialist done"));
    let triage_model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::function_tool_call(Handoff::default_tool_name("Specialist"), "{}", "h1"),
    )]));
    let triage = Agent::new("Triage")
        .model(triage_model)
        .handoffs(vec![handoff(specialist)]);
    let sent = run(triage).await;

    assert_eq!(sent.summary().last_agent_name, "Specialist");
    assert_eq!(sent.completed().value, json!("specialist done"));
}

#[tokio::test]
async fn a_call_waiting_for_approval_interrupts_and_lists_the_call() {
    let tool =
        FunctionTool::constant("danger", "needs a person", "ran").with_needs_resolution(true);
    let agent = Agent::new("a")
        .model(call_then_text("danger"))
        .tools(vec![tool]);
    let mut streamed = Runner::run_streamed(agent, "go", RunOptions::default());
    let sent = drain(&mut streamed).await;

    match &sent.summary().end {
        RunEnd::Interrupted { interruptions, .. } => assert_eq!(interruptions.len(), 1),
        other => panic!("expected an interruption, got {other:?}"),
    }
    // The handle still holds what resuming needs.
    assert!(streamed.is_interrupted());
    streamed.to_state().expect("a paused run has a state");
}

#[tokio::test]
async fn a_cancel_after_the_turn_ends_cancelled_from_the_task() {
    let agent = Agent::new("a")
        .model(call_then_text("echo"))
        .tools(vec![FunctionTool::constant("echo", "e", "ok")]);
    let mut streamed = Runner::run_streamed(agent, "go", RunOptions::default());
    streamed.cancel(CancelMode::AfterTurn);
    let sent = drain(&mut streamed).await;

    assert!(matches!(sent.summary().end, RunEnd::Cancelled));
    assert_eq!(sent.terminal_events(), 1);
}

#[tokio::test]
async fn an_immediate_cancel_is_reported_once_by_the_handle() {
    let agent = Agent::new("a").model(text("hi"));
    let mut streamed = Runner::run_streamed(agent, "go", RunOptions::default());
    streamed.cancel(CancelMode::Immediate);
    let sent = drain(&mut streamed).await;

    assert!(matches!(sent.summary().end, RunEnd::Cancelled));
    assert_eq!(sent.events.len(), 1, "queued events are dropped");
    assert!(streamed.next_event().await.is_none(), "and it is only once");
}
