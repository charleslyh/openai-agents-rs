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
        self.calls.lock().expect("calls").push(Call {
            tools: request.tools.iter().map(|t| t.name.clone()).collect(),
            instructions: request.system_instructions.unwrap_or_default().to_string(),
            input: Value::Array(request.input.to_owned_items()),
            settings: request.model_settings.clone(),
        });
        self.inner.get_response(request).await
    }
}
