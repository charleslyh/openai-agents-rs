//! Tracing
//!
//! A failed or slow run is hard to debug from logs alone once it spans several turns and tool
//! calls: you need the shape of what happened, not just text. Spans give you that shape (agent,
//! turn, generation, function, ...) as the run executes, so you can plug them into your own
//! observability backend instead of guessing from printed output after the fact.
//!
//! A custom `TracingProcessor` replaces the default exporters and gets every span as it starts
//! and ends. Here each finished span is printed; a real one would send spans to your backend.
//!
//! Observe: One line per span, printed when the span ends, so children come before parents:
//!   `generation` and `function` lines first, then `turn`, then `agent`. A tool call appears as a
//!   `function` line between two `generation` lines.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example tracing
//! ```

mod common;

use common::print;

use std::sync::Arc;
use std::time::SystemTime;

use opai_agents::tracing::{set_trace_processors, Span, SpanData, Trace, TracingProcessor};
use opai_agents::{function_tool, Agent, RunOptions, Runner, TracingOptions};

/// Get operations metrics for a city.
#[function_tool]
async fn get_city_metrics(city: String) -> String {
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    format!("{city}: 1200 orders today, 98% on time")
}

/// Prints each span as it ends.
// A trace is one run as a tree of spans: agents, model calls, tool calls, guardrails, handoffs.
struct PrintSpans;

impl TracingProcessor for PrintSpans {
    fn on_trace_start(&self, _trace: &Trace) {}

    fn on_trace_end(&self, _trace: &Trace) {}

    fn on_span_start(&self, _span: &Span) {}

    fn on_span_end(&self, span: &Span) {
        // The `_` arm keeps this compiling when new span kinds are added.
        let (kind, name) = match &span.data {
            SpanData::Agent { name } => ("agent", name.clone()),
            SpanData::Function { name } => ("function", name.clone()),
            SpanData::Generation { model } => ("generation", model.clone()),
            SpanData::Turn {
                turn, agent_name, ..
            } => ("turn", format!("{turn} · {agent_name}")),
            SpanData::Guardrail { name } => ("guardrail", name.clone()),
            SpanData::Handoff {
                from_agent,
                to_agent,
            } => (
                "handoff",
                format!("{from_agent} -> {}", to_agent.as_deref().unwrap_or("?")),
            ),
            SpanData::Task { .. } => ("task", "run".to_string()),
            SpanData::Response { .. } => ("response", "response".to_string()),
            SpanData::Custom { name } => ("custom", name.clone()),
            _ => ("other", String::new()),
        };
        let ms = span
            .ended_at
            .unwrap_or_else(SystemTime::now)
            .duration_since(span.started_at)
            .map_or(0, |d| d.as_millis());
        print::tag("span", &format!("{kind:<10} {name} ({ms} ms)"));
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Global, so call it once at start-up. Only `PrintSpans` receives spans here.
    set_trace_processors(vec![Arc::new(PrintSpans)]);

    let agent = Agent::new("Ops")
        .instructions("Use get_city_metrics for every city you are asked about.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_city_metrics()]);

    // The workflow name groups runs of the same kind in a tracing UI.
    let options =
        RunOptions::new().tracing(TracingOptions::default().workflow_name("tracing-example"));

    let input = "Give me the city metrics for Berlin.";
    print::user(input);

    let result = Runner::run(&agent, input, options).await?;
    print::run_items(&result);

    Ok(())
}
