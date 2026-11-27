//! Shared helpers for live OpenAI examples (env + confirm prompts).
//!
//! Model selection via `OPENAI_API` (example-harness default: chat completions).
//!
//! Note: the crate's own default is the Responses API (Python-aligned); this harness overrides
//! it because most OpenAI-compatible gateways implement Chat Completions SSE first.
//! - `chat` / `chat_completions` / `completions` → Chat Completions
//! - `responses` → Responses API

#![allow(dead_code)]

pub mod model_calls;
pub mod narrator;
pub mod paths;
pub mod print;
pub mod spy;
pub mod stream;

use std::io;
use std::sync::Arc;

use opai_agents::{
    set_default_openai_api, DefaultOpenAiApi, Model, ModelSettings, OpenAIChatCompletionsModel,
    OpenAIResponsesModel, Reasoning, ReasoningEffort, ReasoningSummary,
};

/// Name of the agent in the session examples. Stored-history snapshots reuse it so their
/// `[agent(name)]` header reads exactly like the header of a live transcript.
pub const SESSION_AGENT_NAME: &str = "Assistant";

/// Which OpenAI HTTP API to use for examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExampleApi {
    /// Chat Completions (`/v1/chat/completions`).
    ChatCompletions,
    /// Responses (`/v1/responses`).
    Responses,
}

impl ExampleApi {
    /// Parse from `OPENAI_API` env (default: chat completions).
    pub fn from_env() -> Result<Self, Box<dyn std::error::Error>> {
        let raw = std::env::var("OPENAI_API").unwrap_or_else(|_| "chat_completions".into());
        match raw.to_ascii_lowercase().as_str() {
            "chat" | "chat_completions" | "completions" | "chat-completions" => {
                Ok(Self::ChatCompletions)
            }
            "responses" | "response" => Ok(Self::Responses),
            other => Err(format!(
                "invalid OPENAI_API={other:?}; expected chat_completions|responses"
            )
            .into()),
        }
    }
}

/// Build a model from env. Default API is **chat completions**.
///
/// Env:
/// - `OPENAI_API_KEY` (required)
/// - `OPENAI_MODEL` (required)
/// - `OPENAI_BASE_URL` (optional)
/// - `OPENAI_API` = `chat_completions` (default) | `responses`
pub fn model() -> Result<Arc<dyn Model>, Box<dyn std::error::Error>> {
    let api = ExampleApi::from_env()?;
    let (api_key, model_name, base_url) = openai_env()?;
    match api {
        ExampleApi::ChatCompletions => {
            set_default_openai_api(DefaultOpenAiApi::ChatCompletions);
            Ok(Arc::new(OpenAIChatCompletionsModel::new(
                model_name,
                api_key,
                base_url.as_deref(),
            )))
        }
        ExampleApi::Responses => {
            set_default_openai_api(DefaultOpenAiApi::Responses);
            Ok(Arc::new(OpenAIResponsesModel::new(
                model_name,
                api_key,
                base_url.as_deref(),
            )))
        }
    }
}

/// Default model settings for examples: reasoning off.
///
/// `REASONING_EFFORT` picks a level (`none` | `minimal` | `low` | `medium` | `high`, default
/// `none`); `REASONING` is accepted as a shorthand for `REASONING_EFFORT=high` when it is `1`.
///
/// Leaving `ModelSettings.reasoning` at its default is **not** off: the request then carries no
/// `reasoning_effort`, so the provider applies its own default, and reasoning providers reason.
/// Sending `reasoning_effort: "none"` is what actually switches it off. The model object does not
/// own these settings: they live on the agent and are resolved for every turn.
pub fn model_settings() -> ModelSettings {
    model_settings_from(
        std::env::var("REASONING").ok().as_deref(),
        std::env::var("REASONING_EFFORT").ok().as_deref(),
    )
}

fn model_settings_from(enabled: Option<&str>, effort: Option<&str>) -> ModelSettings {
    let mut settings = ModelSettings::default();
    settings.reasoning = reasoning(enabled, effort);
    settings
}

fn reasoning(enabled: Option<&str>, effort: Option<&str>) -> Option<Reasoning> {
    let effort = match effort {
        Some(level) => level,
        // `REASONING=1` is the older spelling of "think as hard as possible".
        None if enabled.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) => "high",
        None => "none",
    };
    // Off is an explicit `none`, not an absent field: see `model_settings`.
    Some(Reasoning::effort(ReasoningEffort::from(effort)).with_summary(ReasoningSummary::Auto))
}

fn openai_env() -> Result<(String, String, Option<String>), Box<dyn std::error::Error>> {
    let api_key = std::env::var("OPENAI_API_KEY").map_err(|_| "OPENAI_API_KEY is required")?;
    let model_name = std::env::var("OPENAI_MODEL")
        .map_err(|_| "OPENAI_MODEL is required (e.g. deepseek-v4-pro)")?;
    let base_url = std::env::var("OPENAI_BASE_URL").ok();
    Ok((api_key, model_name, base_url))
}

/// Yes/no confirm. `HITL_AUTO=approve|reject` skips the prompt (for CI / scripting).
pub fn confirm(question: &str) -> io::Result<bool> {
    if let Ok(auto) = std::env::var("HITL_AUTO") {
        return Ok(matches!(
            auto.to_ascii_lowercase().as_str(),
            "approve" | "y" | "yes" | "1" | "true"
        ));
    }
    print::tag("confirm", &format!("{question} [y/N]"));
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// The example's input: `EXAMPLE_INPUT` when set, otherwise `default`.
///
/// Only examples whose behaviour depends on the request (guardrail trips, routing, ...) use this;
/// the rest hard-code their input. Nothing is read from stdin. Call [`print::user`] to echo the
/// chosen input in the shared transcript format.
pub fn example_input(default: &str) -> String {
    match std::env::var("EXAMPLE_INPUT") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => default.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_is_off_unless_switched_on() {
        // Off is an explicit `none`: an absent field lets the provider reason.
        for settings in [
            model_settings_from(None, None),
            model_settings_from(Some("0"), Some("none")),
            model_settings_from(Some(""), None),
        ] {
            let reasoning = settings.reasoning.expect("an explicit level");
            assert_eq!(reasoning.effort, Some(ReasoningEffort::None));
        }
    }

    #[test]
    fn reasoning_uses_the_requested_effort() {
        let low = model_settings_from(Some("1"), Some("low"))
            .reasoning
            .unwrap();
        assert_eq!(low.effort, Some(ReasoningEffort::Low));
        assert_eq!(low.summary, Some(ReasoningSummary::Auto));

        let default = model_settings_from(Some("true"), None).reasoning.unwrap();
        assert_eq!(default.effort, Some(ReasoningEffort::High));
        assert_eq!(default.summary, Some(ReasoningSummary::Auto));
    }
}
