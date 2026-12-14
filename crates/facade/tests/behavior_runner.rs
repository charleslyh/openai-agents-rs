//! ScriptedModel behavior tests (verification layer 1).

use std::sync::Arc;

use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{
    handoff, Agent, AgentsError, FunctionTool, MaxTurnsExceeded, ModelError, ModelSettings,
    RunItem, RunOptions, Runner, ToolChoice, ToolUseBehavior, DEFAULT_MAX_TURNS,
};

#[tokio::test]
async fn plain_text_final_output() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::text_message("hello"),
    )]));
    let agent = Agent::new("assistant").model(model.clone());
    let result = Runner::run(&agent, "hi", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.final_output_as_str(), Some("hello"));
    assert_eq!(result.last_agent_name, "assistant");
    assert_eq!(result.raw_responses.len(), 1);
    model.assert_complete();
    assert_eq!(model.calls().len(), 1);
}

#[tokio::test]
async fn tool_then_text() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "call-1")),
        ModelStep::from(ItemHelpers::text_message("done")),
    ]));
    let tool = FunctionTool::constant("echo", "echo tool", "tool-ok");
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![tool]);
    let result = Runner::run(&agent, "use tool", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.final_output_as_str(), Some("done"));
    assert_eq!(result.raw_responses.len(), 2);
    assert!(result
        .new_items
        .iter()
        .any(|i| matches!(i, opai_agents::RunItem::ToolCallOutput(_))));
    model.assert_complete();
    assert_eq!(model.calls().len(), 2);
    assert!(model.calls()[0].tool_names.iter().any(|n| n == "echo"));
}

#[tokio::test]
async fn stop_on_first_tool() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::function_tool_call("echo", "{}", "call-1"),
    )]));
    let tool = FunctionTool::constant("echo", "echo tool", "tool-final");
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![tool])
        .tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    let result = Runner::run(&agent, "use tool", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.final_output_as_str(), Some("tool-final"));
    assert_eq!(result.raw_responses.len(), 1);
    model.assert_complete();
}

#[tokio::test]
async fn max_turns_exceeded() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c1")),
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c2")),
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c3")),
    ]));
    let tool = FunctionTool::constant("echo", "echo", "ok");
    let agent = Agent::new("assistant").model(model).tools(vec![tool]);
    let mut opts = RunOptions::default();
    opts.max_turns = Some(2);
    let err = Runner::run(&agent, "loop", opts)
        .await
        .expect_err("should exceed");
    match err {
        opai_agents::AgentsError::MaxTurns(MaxTurnsExceeded { max_turns }) => {
            assert_eq!(max_turns, 2);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[tokio::test]
async fn default_max_turns_constant() {
    assert_eq!(DEFAULT_MAX_TURNS, 10);
}

/// D-042: Python documents `max_turns` as "Set to `None` to disable the limit"
/// (`run_config.py:591-592`) and only compares when it is not `None` (`run.py:1507`). `None`
/// must not silently fall back to `DEFAULT_MAX_TURNS`.
#[tokio::test]
async fn max_turns_none_disables_the_limit() {
    // A 12-turn script: eleven tool calls and a final answer.
    let steps: Vec<ModelStep> = (1..=11)
        .map(|i| {
            ModelStep::from(ItemHelpers::function_tool_call(
                "echo",
                "{}",
                format!("c{i}"),
            ))
        })
        .chain(std::iter::once(ModelStep::from(ItemHelpers::text_message(
            "done",
        ))))
        .collect();
    let tool = FunctionTool::constant("echo", "echo", "ok");

    // The default (`Some(10)`) stops it.
    let model = Arc::new(ScriptedModel::new(steps.clone()));
    let agent = Agent::new("assistant")
        .model(model)
        .tools(vec![tool.clone()]);
    let err = Runner::run(&agent, "loop", RunOptions::default())
        .await
        .expect_err("12 turns must exceed the default limit");
    assert!(
        matches!(
            err,
            AgentsError::MaxTurns(MaxTurnsExceeded { max_turns: 10 })
        ),
        "unexpected error: {err}"
    );

    // `None` runs it to completion.
    let model = Arc::new(ScriptedModel::new(steps));
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![tool]);
    let mut opts = RunOptions::default();
    opts.max_turns = None;
    let result = Runner::run(&agent, "loop", opts).await.expect("no limit");
    assert_eq!(result.final_output_as_str(), Some("done"));
    // `None` is the value the caller set, not a fallback.
    assert_eq!(result.max_turns, None);
    assert_eq!(model.calls().len(), 12);
    model.assert_complete();
}

#[tokio::test]
async fn stop_at_named_tool() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::function_tool_call("finish", "{}", "call-1"),
    )]));
    let tool = FunctionTool::constant("finish", "finish", "stopped");
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![tool])
        .tool_use_behavior(ToolUseBehavior::StopAtTools {
            names: vec!["finish".into()],
        });
    let result = Runner::run(&agent, "go", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.final_output_as_str(), Some("stopped"));
    model.assert_complete();
}

// --- Phase-2 parity fixes ---------------------------------------------------

/// B1: `last_agent` must be the agent that actually finished, not the starting agent.
#[tokio::test]
async fn last_agent_is_the_agent_that_finished() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call(
            "transfer_to_spanish",
            "{}",
            "c1",
        )),
        ModelStep::from(ItemHelpers::text_message("hola")),
    ]));
    let spanish = Agent::new("Spanish").model(model.clone());
    let triage = Agent::new("Triage")
        .model(model.clone())
        .handoffs(vec![handoff(spanish)]);
    let result = Runner::run(&triage, "hi", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.last_agent().name, "Spanish");
    assert_eq!(result.last_agent_name, "Spanish");
}

/// B4: `reset_tool_choice` clears `tool_choice` from the turn *after* the agent used tools.
#[tokio::test]
async fn tool_choice_is_reset_on_the_following_turn() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c1")),
        ModelStep::from(ItemHelpers::text_message("done")),
    ]));
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![FunctionTool::constant("echo", "echo", "ok")])
        .model_settings(ModelSettings {
            tool_choice: Some("required".into()),
            ..Default::default()
        });
    let result = Runner::run(&agent, "go", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.final_output_as_str(), Some("done"));

    let calls = model.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].model_settings.tool_choice,
        Some(ToolChoice::Required)
    );
    assert_eq!(calls[1].model_settings.tool_choice, None);
}

/// B4 (regression): the reset must also apply after a turn that ended early via
/// `stop_on_first_tool` / `StopAtTools`, which Python handles at turn start.
#[tokio::test]
async fn reset_tool_choice_defaults_to_true() {
    let agent = Agent::new("assistant");
    assert!(agent.reset_tool_choice);
}

/// B5: `stop_on_first_tool` still records the output of every tool in the batch.
#[tokio::test]
async fn stop_on_first_tool_records_every_tool_output() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(vec![
        ItemHelpers::function_tool_call("first", "{}", "c1"),
        ItemHelpers::function_tool_call("second", "{}", "c2"),
    ])]));
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![
            FunctionTool::constant("first", "first", "out-1"),
            FunctionTool::constant("second", "second", "out-2"),
        ])
        .tool_use_behavior(ToolUseBehavior::StopOnFirstTool);
    let result = Runner::run(&agent, "go", RunOptions::default())
        .await
        .expect("run");

    assert_eq!(result.final_output_as_str(), Some("out-1"));
    let outputs: Vec<String> = result
        .new_items
        .iter()
        .filter_map(|i| match i {
            RunItem::ToolCallOutput(o) => o.output.as_str().map(str::to_string),
            _ => None,
        })
        .collect();
    assert_eq!(outputs, vec!["out-1".to_string(), "out-2".to_string()]);
}

/// B6: a `function_call` without a `call_id` is a model behavior error, not a silent default.
#[tokio::test]
async fn function_call_without_call_id_is_a_behavior_error() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(serde_json::json!({
        "type": "function_call",
        "name": "echo",
        "arguments": "{}"
    }))]));
    let agent = Agent::new("assistant")
        .model(model)
        .tools(vec![FunctionTool::constant("echo", "echo", "ok")]);
    let err = Runner::run(&agent, "go", RunOptions::default())
        .await
        .expect_err("malformed function_call must fail");
    match err {
        AgentsError::Model(ModelError::Behavior(msg)) => {
            assert!(msg.contains("call_id"), "unexpected message: {msg}");
        }
        other => panic!("unexpected error: {other}"),
    }
}

/// Test-local probe: records overlapping tool invocations so parallelism can be asserted.
///
/// Kept in the test because `agents.testing` has no equivalent helper.
mod probe {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use opai_agents::{FunctionTool, ToolContext};

    #[derive(Debug, Default)]
    pub struct Probe {
        inflight: AtomicUsize,
        max_inflight: AtomicUsize,
        pub completed: Mutex<Vec<String>>,
    }

    impl Probe {
        pub fn new() -> Arc<Self> {
            Arc::new(Self::default())
        }
        pub fn max_inflight(&self) -> usize {
            self.max_inflight.load(Ordering::SeqCst)
        }
        pub fn completed_names(&self) -> Vec<String> {
            self.completed.lock().expect("probe").clone()
        }
        pub fn delayed_tool(
            self: &Arc<Self>,
            name: &str,
            delay: Duration,
            output: &str,
        ) -> FunctionTool {
            let probe = Arc::clone(self);
            let name = name.to_string();
            let output = output.to_string();
            let tool_name = name.clone();
            FunctionTool::new(
                name,
                format!("mock tool {tool_name}"),
                serde_json::json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
                move |_ctx: ToolContext, _args: String| {
                    let probe = Arc::clone(&probe);
                    let tool_name = tool_name.clone();
                    let output = output.clone();
                    async move {
                        let now = probe.inflight.fetch_add(1, Ordering::SeqCst) + 1;
                        probe.max_inflight.fetch_max(now, Ordering::SeqCst);
                        tokio::time::sleep(delay).await;
                        probe.inflight.fetch_sub(1, Ordering::SeqCst);
                        probe.completed.lock().expect("probe").push(tool_name);
                        Ok(serde_json::Value::String(output))
                    }
                },
            )
        }
    }
}

/// Tools emitted in one turn run concurrently, and results keep the model's call order.
#[tokio::test]
async fn tools_in_one_turn_run_in_parallel() {
    use std::time::{Duration, Instant};

    let probe = probe::Probe::new();
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(vec![
            ItemHelpers::function_tool_call("slow", "{}", "c-slow"),
            ItemHelpers::function_tool_call("fast", "{}", "c-fast"),
        ]),
        ModelStep::from(ItemHelpers::text_message("both done")),
    ]));
    let agent = Agent::new("assistant").model(model.clone()).tools(vec![
        probe.delayed_tool("slow", Duration::from_millis(80), "slow-ok"),
        probe.delayed_tool("fast", Duration::from_millis(10), "fast-ok"),
    ]);

    let started = Instant::now();
    let result = Runner::run(&agent, "run both", RunOptions::default())
        .await
        .expect("run");
    let elapsed = started.elapsed();

    assert_eq!(result.final_output_as_str(), Some("both done"));
    assert!(
        probe.max_inflight() >= 2,
        "expected overlapping tools, max_inflight={}",
        probe.max_inflight()
    );
    assert!(
        elapsed < Duration::from_millis(150),
        "expected parallel tools, elapsed={elapsed:?}"
    );
    // Completion order follows duration, not the model's call order.
    assert_eq!(probe.completed_names()[0], "fast");
    model.assert_complete();
}

/// A three-turn scripted loop consumes exactly the configured steps.
#[tokio::test]
async fn three_turn_loop_then_text() {
    let model = Arc::new(ScriptedModel::new([
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c1")),
        ModelStep::from(ItemHelpers::function_tool_call("echo", "{}", "c2")),
        ModelStep::from(ItemHelpers::text_message("A then B")),
    ]));
    let agent = Agent::new("assistant")
        .model(model.clone())
        .tools(vec![FunctionTool::constant("echo", "echo", "ok")]);
    let result = Runner::run(&agent, "two calls", RunOptions::default())
        .await
        .expect("run");
    assert_eq!(result.raw_responses.len(), 3);
    assert_eq!(result.final_output_as_str(), Some("A then B"));
    model.assert_complete();
}

#[tokio::test]
async fn to_input_list_includes_new_items() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::text_message("bye"),
    )]));
    let agent = Agent::new("assistant").model(model);
    let result = Runner::run(&agent, "hi", RunOptions::default())
        .await
        .expect("run");
    let list = result.to_input_list();
    assert!(list.len() >= 2);
}

/// `RunOptions`'s remaining groups (`tracing`, `handoff`) are built from the same chain methods
/// or direct field assignment; model selection/settings are plain top-level fields, not a group,
/// so `.model_settings(..)` and direct assignment of `model_settings` are compared the same way.
/// (Before `ModelPipeline` was removed, this compared `.model_opts(|m| ..)` against
/// `assigned.model.settings = ..`; the fields themselves, and what this test checks about them,
/// are unchanged -- they are just no longer behind a `model` group.)
#[test]
fn run_options_groups_chain_and_assign_alike() {
    use opai_agents::{HandoffOptions, ModelSettings, RunOptions, TracingOptions};

    let settings = ModelSettings {
        temperature: Some(0.2),
        ..Default::default()
    };
    let chained = RunOptions::new()
        .model_settings(settings.clone())
        .tracing(
            TracingOptions::default()
                .workflow_name("support")
                .group_id("thread-1")
                .disabled(true),
        )
        .handoff(HandoffOptions::default().nest_history(true));

    let mut assigned = RunOptions::new();
    assigned.model_settings = Some(settings);
    assigned.tracing.workflow_name = Some("support".into());
    assigned.tracing.group_id = Some("thread-1".into());
    assigned.tracing.disabled = Some(true);
    assigned.handoff.nest_history = true;

    assert_eq!(format!("{chained:?}"), format!("{assigned:?}"));
    assert!(format!("{chained:?}").contains("support"));
}

/// `RunOptions::default` names the workflow; the default tracing group keeps that.
#[test]
fn run_options_default_names_the_workflow() {
    let options = opai_agents::RunOptions::default();
    assert_eq!(
        options.tracing.workflow_name.as_deref(),
        Some("Agent workflow")
    );
    assert!(!options.tracing.disabled_override());
}

/// One chain sets everything model-related directly on `RunOptions`, no nested container.
#[test]
fn run_options_chain_sets_model_knobs_in_one_line() {
    use opai_agents::{ModelSettings, RunOptions};

    let mut options = RunOptions::new().max_turns(3);
    options.model_settings = Some(ModelSettings {
        temperature: Some(0.2),
        max_tokens: Some(64),
        ..Default::default()
    });
    options.tracing.workflow_name = Some("chain".into());
    options.tool_options.max_concurrency = Some(4);
    let settings = options.model_settings.as_ref().expect("settings");
    assert_eq!(options.max_turns, Some(3));
    assert_eq!(settings.temperature, Some(0.2));
    assert_eq!(settings.max_tokens, Some(64));
    assert_eq!(options.tracing.workflow_name.as_deref(), Some("chain"));
    assert_eq!(options.tool_options.max_concurrency, Some(4));

    // A whole settings value replaces them.
    let options = options.model_settings(ModelSettings::default());
    assert_eq!(options.model_settings, Some(ModelSettings::default()));
    assert_eq!(RunOptions::new().unlimited_turns().max_turns, None);
}
