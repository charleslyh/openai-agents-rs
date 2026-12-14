//! A live console for runs (Rust-only)
//!
//! Shows how to watch runs in a browser as they happen. Spans say what happened and how long it
//! took, but never hold a prompt, a reply or a tool argument; a console that shows a conversation
//! needs those, so they travel on a channel of their own:
//! * A `TranscriptHub` that anything can attach to, filled by a `RunHooks` recorder.
//! * `ConsoleLink`, one such attachment, sends spans and conversation to `opai-console`, a
//!   separate program that draws them in a browser.
//!
//! Observe: In the browser at the console address, each run appears with its spans and its
//!   conversation. With `CONSOLE_CONTENT=0` only names, ids and counts appear. If the console is
//!   not running, the example still finishes and reports undelivered events.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//! * `CONSOLE_ADDR` -- where the console is. Default `127.0.0.1:7077`.
//! * `CONSOLE_TOKEN` -- the bearer token, when the console was started with one.
//! * `CONSOLE_CONTENT=0` -- send names, ids and counts only; no prompt, reply or tool payload.
//!
//! ```bash
//! # terminal 1: the console (listens on 127.0.0.1:7077, loopback only)
//! cargo run -p opai-agents-console
//! # terminal 2: a few runs; open http://127.0.0.1:7077/
//! cargo run -p opai-agents-examples --example console
//! ```
//!
//! To read the conversation without the console, attach your own sink instead:
//! `hub.attach(Arc::new(|event: &TranscriptEvent| print::tag("event", &event.to_json().to_string())))`.

mod common;

use common::print;

use std::time::Duration;

use opai_agents::observability::{ConsoleLink, LinkConfig, TranscriptHub};
use opai_agents::tracing::set_trace_processors;
use opai_agents::{function_tool, Agent, RunOptions, Runner, TracingOptions};

/// Get operations metrics for a city.
#[function_tool]
async fn get_city_metrics(city: String) -> String {
    tokio::time::sleep(Duration::from_millis(300)).await;
    format!("{city}: 1200 orders today, 98% on time")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::var("CONSOLE_ADDR").unwrap_or_else(|_| "127.0.0.1:7077".into());
    let token = std::env::var("CONSOLE_TOKEN").ok();
    let content = std::env::var("CONSOLE_CONTENT").map_or(true, |v| v != "0");

    // One hub per process, recorders per run. `metadata_only` keeps text from leaving the process.
    let hub = if content {
        TranscriptHub::new()
    } else {
        TranscriptHub::new().metadata_only()
    };

    // Delivery runs on background threads, so a slow or absent console never blocks a run
    // (undelivered events are counted, see `dropped()` below).
    let link = ConsoleLink::start(LinkConfig::new(addr.clone()).token(token), &hub)?;

    // This is how spans reach the console.
    set_trace_processors(vec![link.processor()]);
    print::tag("console", &format!("sending to http://{addr}/"));

    let agent = Agent::new("Ops")
        .instructions("Use get_city_metrics for every city you are asked about.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_city_metrics()]);

    for (n, city) in ["Berlin", "Paris"].iter().enumerate() {
        // One id for both, so the console can join a run's spans with its conversation.
        let run_id = format!("example-{}-{n}", std::process::id());
        let options = RunOptions::new()
            .hooks(hub.recorder(run_id.clone()))
            .tracing(TracingOptions::default().workflow_name(run_id.clone()));
        let input = format!("Give me the city metrics for {city}.");
        print::user(&input);
        let result = Runner::run(&agent, input, options).await?;
        print::run_items(&result);
    }

    // The writers are behind: ask them to catch up before the process ends.
    link.flush();
    print::note(&format!(
        "sent; {} events could not be delivered",
        link.dropped()
    ));
    Ok(())
}
