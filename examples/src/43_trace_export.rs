//! Exporting traces, and counting what a run cost (Rust-only)
//!
//! Shows how to export spans without slowing the agent. A `TracingProcessor` is called from inside
//! the run loop, so a processor that writes to a file or collector would put a round trip on the
//! critical path of every span.
//! * `BatchedProcessor` only turns the span into JSON and queues it; a thread of its own writes.
//! * A full queue drops the event instead of waiting, and `dropped()` says how many were lost.
//! * `force_flush` lets the writer catch up before exit, waiting at most two seconds.
//!
//! The same pipeline also feeds a `MetricsSink`, which counts turns, tool calls, failures, tokens
//! and a cost you can quote to an operator -- the two sections below run it once per sink, because
//! installing a processor replaces the installed one rather than adding to it.
//!
//! The JSONL file holds one object per event; `jq <file>` reads it.
//!
//! Observe: An `[export]` line with the file path, a `trace flushed (N events dropped)` note
//!   (normally 0), and a `[metrics]` line with turns, tool calls, failure rate, tokens and cost
//!   computed from the prices you gave. `jq` on the file shows one span per line.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example trace_export
//! ```

mod common;

use common::{paths, print};

use std::sync::Arc;
use std::time::Duration;

use opai_agents::observability::{
    BatchedProcessor, EventSink, JsonlSink, Metrics, MetricsSink, Price, PriceTable,
};
use opai_agents::tracing::{set_trace_processors, TracingProcessor};
use opai_agents::{function_tool, Agent, RunOptions, Runner, TracingOptions};

/// How many events may be waiting to be written before the queue starts dropping.
const QUEUE_CAPACITY: usize = 1024;

/// How long a lone event may sit in the queue before it is written.
const LONE_EVENT_WAIT: Duration = Duration::from_millis(200);

/// Get operations metrics for a city.
#[function_tool]
async fn get_city_metrics(city: String) -> String {
    tokio::time::sleep(Duration::from_millis(300)).await;
    format!("{city}: 1200 orders today, 98% on time")
}

/// Export spans to `sink` and drop the processor once the run's events are on disk.
///
/// `set_trace_processors` *replaces* whatever was installed, so a second sink in the same process
/// stops the first one receiving events. That is why `main` runs one sink, then the other,
/// instead of installing both at once.
fn tracing_processor(sink: impl EventSink) -> Arc<BatchedProcessor> {
    let processor = BatchedProcessor::spawn(sink, QUEUE_CAPACITY, LONE_EVENT_WAIT);
    let installed: Arc<dyn TracingProcessor> = processor.clone();
    set_trace_processors(vec![installed]);
    processor
}

/// Run `input` on `agent`, then let the processor write everything it queued.
async fn export_one_run(
    agent: &Agent,
    input: &str,
    processor: &BatchedProcessor,
) -> Result<(), Box<dyn std::error::Error>> {
    let result = Runner::run(
        agent,
        input,
        RunOptions::new().tracing(TracingOptions::default().workflow_name("trace-export")),
    )
    .await?;
    print::run_items(&result);
    // The writer is behind: ask it to catch up before the process ends.
    processor.force_flush();
    Ok(())
}

/// Spans to a JSONL file: the "keep a record" facet.
async fn span_export(agent: &Agent) -> Result<(), Box<dyn std::error::Error>> {
    // One JSON object per line, readable by `jq` or a log shipper. Other sinks plug in the same way.
    let sink = JsonlSink::open(paths::example_path("agents-traces")?.join("traces.jsonl"))?;
    print::tag(
        "export",
        &format!("writing spans to {}", sink.path().display()),
    );

    let input = "Give me the city metrics for Berlin.";
    print::user(input);

    let processor = tracing_processor(sink);
    export_one_run(agent, input, &processor).await?;

    print::note(&format!(
        "trace flushed ({} events dropped)",
        processor.dropped()
    ));
    Ok(())
}

/// The same pipeline with a `MetricsSink`: the "tell an operator what it cost" facet.
async fn cost_report(agent: &Agent) -> Result<(), Box<dyn std::error::Error>> {
    let metrics = Arc::new(Metrics::new());
    let counting = tracing_processor(MetricsSink::new(
        Arc::clone(&metrics),
        Arc::new(price_table()),
    ));

    export_one_run(agent, "And for Paris?", &counting).await?;
    print::tag("metrics", &summary_line(&metrics));
    Ok(())
}

/// Prices differ by model and change, so you supply them (dollars per million tokens, input then
/// output). Without an entry the cost stays at zero.
fn price_table() -> PriceTable {
    let mut prices = PriceTable::new();
    prices.set(
        std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o".into()),
        Price::new(2.50, 10.00),
    );
    prices
}

/// One line an operator can read: what the run did and what it cost.
fn summary_line(metrics: &Metrics) -> String {
    format!(
        "turns={} tool_calls={} tool_failures={} failure_rate={:.0}% tokens={}+{} cost=${:.4}",
        metrics.turns(),
        metrics.tool_calls(),
        metrics.tool_failures(),
        metrics.tool_failure_rate() * 100.0,
        metrics.input_tokens(),
        metrics.output_tokens(),
        metrics.cost_usd(),
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Ops")
        .instructions("Use get_city_metrics for every city you are asked about.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_city_metrics()]);

    span_export(&agent).await?;
    cost_report(&agent).await?;
    Ok(())
}
