//! A model wrapper that records what each call was given, then asks the real model.
//!
//! Some examples show something the model *received* (the system prompt, the tools offered, the
//! history after a filter) rather than something it said. The wrapper changes nothing: every call
//! goes to the wrapped model, and a copy of the request is kept for the example to print.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use opai_agents::{Model, ModelError, ModelRequest, ModelResponse, ModelSettings};
use serde_json::Value;

/// What one model call was given.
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
    /// What the model answered: the output items of the response (empty until it arrives, and
    /// when the call failed).
    pub output: Vec<Value>,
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

/// Records every request, then delegates to the wrapped model.
pub struct Spy {
    inner: Arc<dyn Model>,
    calls: Mutex<Vec<Call>>,
}

impl Spy {
    pub fn new(inner: Arc<dyn Model>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            calls: Mutex::new(Vec::new()),
        })
    }

    /// The requests seen so far, oldest first.
    pub fn calls(&self) -> Vec<Call> {
        self.calls.lock().expect("calls").clone()
    }
}

#[async_trait]
impl Model for Spy {
    async fn get_response(&self, request: ModelRequest<'_>) -> Result<ModelResponse, ModelError> {
        let index = {
            let mut calls = self.calls.lock().expect("calls");
            calls.push(Call {
                tools: request.tools.iter().map(|t| t.name.clone()).collect(),
                instructions: request.system_instructions.unwrap_or_default().to_string(),
                input: Value::Array(request.input.to_owned_items()),
                settings: request.model_settings.clone(),
                output: Vec::new(),
            });
            calls.len() - 1
        };
        let response = self.inner.get_response(request).await?;
        self.calls.lock().expect("calls")[index].output = response.output.clone();
        Ok(response)
    }
}
