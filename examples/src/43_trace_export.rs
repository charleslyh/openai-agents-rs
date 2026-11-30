//! Exporting traces, and counting what a run cost (Rust-only)
//!
//! Shows how to export spans without slowing the agent. A `TracingProcessor` is called from inside
//! the run loop, so a processor that writes to a file or collector would put a round trip on the
//! critical path of every span.
//! * `BatchedProcessor` only turns the span into JSON and queues it; a thread of its own writes.
//! * A full queue drops the event instead of waiting, and `dropped()` says how many were lost.
//! * `force_flush` lets the writer catch up before exit, waiting at most two seconds.
//! * The same pipeline with a `MetricsSink` yields counters and a running cost instead of a log.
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
    let dir = paths::example_path("agents-traces")?;
    let path = dir.join("traces.jsonl");

    // One JSON object per line, readable by `jq` or a log shipper. Other sinks plug in the same way.
    let sink = JsonlSink::open(&path)?;
    print::tag(
        "export",
        &format!("writing spans to {}", sink.path().display()),
    );

    // Up to 1024 events may wait; a lone event waits at most 200 ms. Both bound memory and delay.
    let processor = BatchedProcessor::spawn(sink, 1024, Duration::from_millis(200));
    set_trace_processors(vec![processor.clone()]);

    let agent = Agent::new("Ops")
        .instructions("Use get_city_metrics for every city you are asked about.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_city_metrics()]);

    let input = "Give me the city metrics for Berlin.";
    print::user(input);
    let result = Runner::run(
        &agent,
        input,
        RunOptions::new().workflow_name("trace-export"),
    )
    .await?;
    print::run_items(&result);

    // The writer is behind: ask it to catch up before the process ends.
    processor.force_flush();
    print::note(&format!(
        "trace flushed ({} events dropped)",
        processor.dropped()
    ));

    // Same pipeline, different sink: an operator's numbers instead of a log.
    let metrics = Arc::new(Metrics::new());

    // Prices differ by model and change, so you supply them (dollars per million tokens, input
    // then output). Without an entry the cost stays at zero.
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
    print::tag(
        "metrics",
        &format!(
            "turns={} tool_calls={} tool_failures={} failure_rate={:.0}% tokens={}+{} cost=${:.4}",
            metrics.turns(),
            metrics.tool_calls(),
            metrics.tool_failures(),
            metrics.tool_failure_rate() * 100.0,
            metrics.input_tokens(),
            metrics.output_tokens(),
            metrics.cost_usd(),
        ),
    );
    Ok(())
}
