//! Exporting traces, and counting what a run cost (Rust-only, X-018)
//!
//! A `TracingProcessor` is called from inside the run loop, so anything it does there is on the
//! critical path: a processor that writes to a file or a collector would make every span cost a
//! round trip, and a slow one would slow the agent down.
//!
//! `BatchedProcessor` does as little as it can in the callback — turn the span into JSON and hand
//! it to a queue — and writes on a thread of its own. A full queue drops the event instead of
//! waiting, and `dropped()` says how many were lost. `force_flush` asks the writer to catch up and
//! waits at most two seconds.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example trace_export
//! TRACE_DIR=/tmp/traces cargo run -p opai-agents-examples --example trace_export
//! ```
//!
//! No key is needed: without `OPENAI_API_KEY` the offline model answers.
//!
//! The JSONL file holds one object per event; `jq <file>` reads it.

mod common;

use std::sync::Arc;
use std::time::Duration;

use opai_agents::observability::{BatchedProcessor, JsonlSink, Metrics, MetricsSink, PriceTable};
use opai_agents::tracing::{set_trace_processors, TracingProcessor};
use opai_agents::{function_tool, Agent, RunOptions, Runner};

/// Get operations metrics for a city.
#[function_tool]
async fn get_city_metrics(city: String) -> String {
    tokio::time::sleep(Duration::from_millis(300)).await;
    format!("{city}: 1200 orders today, 98% on time")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("TRACE_DIR").unwrap_or_else(|_| "/tmp/agents-traces".into());
    let path = std::path::PathBuf::from(&dir).join("traces.jsonl");

    // A sink is where events end up. `JsonlSink` appends one JSON object per line, which `jq`,
    // a log shipper or a notebook can read. Other sinks plug in the same way.
    let sink = JsonlSink::open(&path)?;
    println!("writing spans to {}", sink.path().display());

    // 1024 events may be waiting; a lone event sits at most 200 ms.
    // `BatchedProcessor` moves the sink's I/O off the agent's path: the run only drops events
    // in a queue, and a background task writes them. When the queue is full, events are dropped
    // and counted rather than slowing the run.
    let processor = BatchedProcessor::spawn(sink, 1024, Duration::from_millis(200));
    set_trace_processors(vec![processor.clone()]);

    let agent = Agent::new("Ops")
        .instructions("Use get_city_metrics for every city you are asked about.")
        .model(common::model_or_offline()?)
        .tools(vec![get_city_metrics()]);

    let input = "Give me the city metrics for Berlin.";
    common::fmt::print_user(input);
    let result = Runner::run(
        &agent,
        input,
        RunOptions::new().workflow_name("trace-export"),
    )
    .await?;
    common::fmt::print_final_output("Ops", result.final_output_as_str().unwrap_or_default());

    // The writer is behind: ask it to catch up before the process ends.
    processor.force_flush();
    common::fmt::print_note(&format!(
        "exported to {} ({} events dropped)",
        path.display(),
        processor.dropped()
    ));

    // The same events, counted instead of written: an operator's numbers, not a log.
    // Same pipeline, different sink: `MetricsSink` turns spans into counters and a running cost.
    let metrics = Arc::new(Metrics::new());

    // Cost needs prices, which differ by model and change over time, so you supply them (here
    // dollars per million tokens, input then output). Without an entry for the model the cost
    // stays at zero.
    let mut prices = PriceTable::new();
    prices.set(
        std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o".into()),
        opai_agents::observability::Price::new(2.50, 10.00),
    );
    let counting = BatchedProcessor::spawn(
        MetricsSink::new(Arc::clone(&metrics), Arc::new(prices)),
        1024,
        Duration::from_millis(200),
    );
    set_trace_processors(vec![counting.clone()]);
    Runner::run(
        &agent,
        "And for Paris?",
        RunOptions::new().workflow_name("trace-export"),
    )
    .await?;
    counting.force_flush();
    println!(
        "turns={} tool_calls={} tool_failures={} failure_rate={:.0}% tokens={}+{} cost=${:.4}",
        metrics.turns(),
        metrics.tool_calls(),
        metrics.tool_failures(),
        metrics.tool_failure_rate() * 100.0,
        metrics.input_tokens(),
        metrics.output_tokens(),
        metrics.cost_usd(),
    );
    Ok(())
}
