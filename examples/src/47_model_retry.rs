//! Retrying a failed model call (Rust-only walkthrough of `ModelRetrySettings`)
//!
//! `settings` shows the one-line form (`retry_policies::network_error()`). This example is about
//! the three decisions behind it:
//!
//! * **Whether** to retry: a `RetryPolicy`. The ready-made ones (`network_error`, `http_status`,
//!   `retry_after`, `provider_suggested`, `never`) combine with `any` / `all`. Nothing is retried
//!   unless you give a policy: a bare `max_retries` does not retry on its own.
//! * **How long** to wait: exponential backoff from `ModelRetryBackoffSettings`, unless the
//!   server asked for a delay (`retry-after` / `retry-after-ms`), which wins.
//! * **How often**: `max_retries`; when they run out, the last error is returned.
//!
//! A retried attempt counts as a request in `result.usage` (with zero tokens), so a flaky
//! provider shows up in the numbers.
//!
//! A real provider rarely fails on demand, so the real model is wrapped in `Flaky`, which raises
//! the errors listed for a case before it lets a call through. Each case is therefore repeatable:
//!
//! 1. A 429 with a `retry-after-ms` header, then a dropped connection, then a real answer.
//! 2. A 400 (a bad request): the policy does not match, so the run fails at once.
//! 3. A dropped connection that never recovers: retries run out and the error comes back.
//!
//! Observe: Scenario 1: retries then a real answer, and `requests` counts the failed attempts.
//!   Scenario 2: fails at once with no retry. Scenario 3: retries run out and the last error is
//!   returned.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example model_retry
//! ```

mod common;

use common::print;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use opai_agents::{
    retry_policies, Agent, Model, ModelConnectionError, ModelError, ModelRequest, ModelResponse,
    ModelRetryBackoffSettings, ModelRetrySettings, ModelSettings, ModelStatusError, RunOptions,
    Runner,
};
use serde_json::json;

/// Raises the queued errors first, one per call, then passes calls to the real model.
struct Flaky {
    inner: Arc<dyn Model>,
    failures: Mutex<VecDeque<ModelError>>,
    attempts: AtomicUsize,
}

#[async_trait]
impl Model for Flaky {
    async fn get_response(&self, request: ModelRequest<'_>) -> Result<ModelResponse, ModelError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        let failure = self.failures.lock().expect("failures").pop_front();
        match failure {
            Some(error) => Err(error),
            None => self.inner.get_response(request).await,
        }
    }
}

// The two helpers below build the errors a provider would raise, so the scenarios are
// repeatable. Retry decisions look at exactly these fields: the status code, the headers
// and the error kind.
fn status(code: u16, headers: &[(&str, &str)]) -> ModelError {
    ModelError::Status(Box::new(ModelStatusError {
        status_code: code,
        message: format!("HTTP {code}"),
        body: json!({"error": {"code": format!("http_{code}")}}),
        headers: headers
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<BTreeMap<_, _>>(),
    }))
}

fn dropped_connection() -> ModelError {
    ModelError::Connection(ModelConnectionError {
        message: "connection reset by peer".into(),
        is_timeout: false,
    })
}

/// Retry rate limits, server errors and network failures, honouring `retry-after`.
fn settings() -> ModelSettings {
    // Policies are small predicates. `any` retries when at least one matches; `all` needs every
    // one. Anything not matched (a 400, say) fails at once, as it should: retrying cannot fix it.
    let policy = retry_policies::any(vec![
        retry_policies::http_status([429, 500, 502, 503]),
        retry_policies::network_error(),
        retry_policies::retry_after(),
    ]);

    // The wait before retry n grows geometrically. A server's `retry-after` always wins over this.
    let backoff = ModelRetryBackoffSettings {
        initial_delay: Some(0.1), // seconds; 0.1, 0.2, 0.4 ... up to `max_delay`
        max_delay: Some(2.0),
        multiplier: Some(2.0),
        jitter: Some(false), // keep the demo's timings readable; leave jitter on in production
    };
    ModelSettings {
        // 3 = retries after the first attempt, so a call is made at most 4 times.
        retry: Some(ModelRetrySettings::new(3, policy).with_backoff(backoff)),
        ..common::model_settings()
    }
}

async fn scenario(
    title: &str,
    failures: Vec<ModelError>,
) -> Result<(), Box<dyn std::error::Error>> {
    print::tag("scenario", title);
    let model = Arc::new(Flaky {
        inner: common::model()?,
        failures: Mutex::new(failures.into()),
        attempts: AtomicUsize::new(0),
    });
    let agent = Agent::new("Assistant")
        .model(Arc::clone(&model) as Arc<dyn Model>)
        .model_settings(settings());

    let started = Instant::now();
    let outcome = Runner::run(&agent, "Hello!", RunOptions::new()).await;
    let elapsed = started.elapsed();

    let mut lines = vec![format!(
        "model calls : {}",
        model.attempts.load(Ordering::SeqCst)
    )];
    match outcome {
        Ok(result) => {
            lines.push(format!(
                "answer      : {}",
                result.final_output_as_str().unwrap_or_default()
            ));
            lines.push(format!("usage       : {} requests", result.usage.requests));
        }
        Err(error) => lines.push(format!("failed with : {error}")),
    }
    lines.push(format!("took        : {} ms", elapsed.as_millis()));
    print::tag_block("result", &lines.join("\n"));
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    scenario(
        "429 (asks to wait 300 ms), dropped connection, then success",
        vec![
            status(429, &[("retry-after-ms", "300")]),
            dropped_connection(),
        ],
    )
    .await?;

    scenario(
        "400 bad request: not in the policy, so no retry",
        vec![status(400, &[])],
    )
    .await?;

    scenario(
        "the connection never recovers: 3 retries, then the error",
        (0..4).map(|_| dropped_connection()).collect(),
    )
    .await
}
