//! Shared by the tool-policy examples: run an agent once and print every model call it made.
//!
//! One block per call shows what the model was offered, what it asked for, what the tool returned
//! and what it wrote, so the effect of a setting is visible call by call.
//!
//! The record comes from `RunHooks::on_llm_attempt`, which fires for every attempt of every model
//! call (retries and failures included) with the settings and tools it was given, so no model
//! wrapper is needed.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use opai_agents::{
    Agent, FunctionTool, LlmAttempt, ModelError, ModelResponse, ModelSettings, RunContextWrapper,
    RunHooks, RunItem, RunOptions, RunResult, Runner,
};
use serde_json::Value;

use super::print;

pub const QUESTION: &str = "Where is my order?";
pub const LOOKUP_FIRST: &str = "Call lookup once to find the order status, then answer.";

/// One model call as it was seen by the hooks.
#[derive(Clone)]
pub struct Call {
    /// Names of the tools offered to the model.
    pub tools: Vec<String>,
    /// The system instructions.
    pub instructions: String,
    /// The conversation, as Responses input items.
    pub input: Value,
    /// The model settings of the call.
    pub settings: ModelSettings,
    /// What the model answered: the output of the response (empty when the attempt failed).
    pub output: Vec<Value>,
    /// The error of a failed attempt.
    pub error: Option<String>,
}

impl Call {
    /// The text of the answer, if the model wrote any.
    pub fn text(&self) -> String {
        self.output
            .iter()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().into_iter().flatten())
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("")
    }

    /// The tools the model asked for: `(call_id, name, arguments)`.
    pub fn tool_calls(&self) -> Vec<(String, String, String)> {
        self.output
            .iter()
            .filter(|item| item["type"] == "function_call")
            .map(|item| {
                (
                    item["call_id"].as_str().unwrap_or("?").to_string(),
                    item["name"].as_str().unwrap_or("?").to_string(),
                    item["arguments"].as_str().unwrap_or("{}").to_string(),
                )
            })
            .collect()
    }

    /// The tool results this call was given: `(call_id, output)`.
    pub fn tool_outputs(&self) -> Vec<(String, String)> {
        self.input
            .as_array()
            .into_iter()
            .flatten()
            .filter(|item| item["type"] == "function_call_output")
            .map(|item| {
                let output = match &item["output"] {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                };
                (item["call_id"].as_str().unwrap_or("?").to_string(), output)
            })
            .collect()
    }
}

/// Records every model attempt through `RunHooks`.
#[derive(Default)]
pub struct Trace(Mutex<Vec<Call>>);

impl Trace {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// The attempts seen so far, oldest first.
    pub fn calls(&self) -> Vec<Call> {
        self.0.lock().expect("calls").clone()
    }
}

#[async_trait]
impl RunHooks for Trace {
    async fn on_llm_attempt(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        attempt: &LlmAttempt<'_>,
        outcome: Result<&ModelResponse, &ModelError>,
    ) {
        let mut calls = self.0.lock().expect("calls");
        calls.push(Call {
            tools: attempt.tools.iter().map(|t| t.name.clone()).collect(),
            instructions: attempt.system_prompt.unwrap_or_default().to_string(),
            input: Value::Array(attempt.input_items.to_vec()),
            settings: attempt.model_settings.clone(),
            output: outcome
                .as_ref()
                .map(|response| response.output.clone())
                .unwrap_or_default(),
            error: outcome.as_ref().err().map(|error| error.to_string()),
        });
    }
}

/// An agent with the given tools, and the hooks that record its model calls.
pub fn agent(
    instructions: &str,
    tools: Vec<FunctionTool>,
) -> Result<(Agent, Arc<Trace>), Box<dyn std::error::Error>> {
    let trace = Trace::new();
    let agent = Agent::new("Assistant")
        .instructions(instructions)
        .model(super::model()?)
        .tools(tools);
    Ok((agent, trace))
}

/// The `(call_id, output)` of every tool the run executed.
fn tool_results(result: &RunResult) -> Vec<(String, String)> {
    result
        .new_items
        .iter()
        .filter_map(|item| match item {
            RunItem::ToolCallOutput(out) => Some((
                out.raw_item["call_id"].as_str().unwrap_or("?").to_string(),
                match &out.output {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                },
            )),
            _ => None,
        })
        .collect()
}

/// One block per model call: what it was offered, what the model did, and what came back.
///
/// `ran` are the tool results of the run, for the last call: with a behavior that stops after a
/// tool there is no later call whose input would carry them.
fn trace(calls: &[Call], ran: &[(String, String)], ending: &str) -> String {
    let mut lines = Vec::new();
    for (i, call) in calls.iter().enumerate() {
        lines.push(format!(
            "model call {}: offered [{}], tool_choice {:?}",
            i + 1,
            call.tools.join(", "),
            call.settings.tool_choice
        ));
        if let Some(error) = &call.error {
            lines.push(format!("  attempt failed: {error}"));
        }
        for (id, name, arguments) in call.tool_calls() {
            let result = calls
                .iter()
                .flat_map(Call::tool_outputs)
                .chain(ran.iter().cloned())
                .find(|(call_id, _)| *call_id == id)
                .map_or(
                    "(not run: the run ended first)".to_string(),
                    |(_, output)| output,
                );
            lines.push(format!("  model asked  : {name}({arguments})"));
            lines.push(format!("  tool returned: {result}"));
        }
        let text = call.text();
        if !text.is_empty() {
            lines.push(format!("  model wrote  : {text}"));
        }
    }
    lines.push(format!("{ending}  (model calls: {})", calls.len()));
    lines.join("\n")
}

/// Run `agent` once and print every model call, with how many there were. `on_error` words the
/// last line when the run fails.
pub async fn report(
    title: &str,
    (agent, trace_hooks): (Agent, Arc<Trace>),
    options: RunOptions,
    on_error: &str,
) {
    let outcome = Runner::run(
        &agent,
        QUESTION,
        options.hooks(Arc::clone(&trace_hooks) as Arc<dyn RunHooks>),
    )
    .await;
    let (ran, ending) = match &outcome {
        Ok(result) => (
            tool_results(result),
            format!("=> run ended with: {}", result.final_output),
        ),
        Err(error) => (Vec::new(), format!("=> {on_error}: {error}")),
    };
    print::tag_block(title, &trace(&trace_hooks.calls(), &ran, &ending));
}
