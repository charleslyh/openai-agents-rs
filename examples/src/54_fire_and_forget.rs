//! Fire-and-forget run: one side starts it, the other only reads the event stream
//!
//! The last event of every streamed run is `StreamEvent::RunCompleted`. It states how the run
//! ended, the final output (with where it came from) and the token usage, so a reader that holds
//! neither the stream handle nor `Runner`'s return value (an SSE bridge, a log writer) still
//! learns the outcome.
//!
//! Observe: The `output` block, an `origin` line (`tool results [...]` here, since the tool result
//!   is the reply), and a usage line, all printed by the reader after the last event. The writer
//!   holds no handle, so the reader seeing them is the point.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`, `OPENAI_API`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example fire_and_forget
//! ```

mod common;

use common::print;

use opai_agents::{
    function_tool, Agent, OutputOrigin, RunEnd, RunOptions, Runner, StreamEvent, ToolUseBehavior,
};
use tokio::sync::mpsc;

/// Return the current weather for a city.
#[function_tool]
fn get_weather(city: String) -> String {
    format!("{city}: sunny, 22C")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The tool result becomes the reply directly, so no assistant message is produced; the
    // terminal event is where the reader finds the answer.
    let agent = Agent::new("Weather")
        .instructions("Call `get_weather` for the city the user names.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![get_weather()])
        .tool_use_behavior(ToolUseBehavior::StopOnFirstTool);

    print::user("Weather in Paris?");

    // Writer side: start the run and hand every event to a channel. It keeps no handle.
    let (tx, mut rx) = mpsc::channel::<StreamEvent>(64);
    tokio::spawn(async move {
        let mut streamed = Runner::run_streamed(agent, "Weather in Paris?", RunOptions::default());
        while let Some(event) = streamed.next_event().await {
            let Ok(event) = event else { continue };
            if tx.send(event).await.is_err() {
                break;
            }
        }
    });

    // Reader side: only the event stream.
    while let Some(event) = rx.recv().await {
        let StreamEvent::RunCompleted(summary) = event else {
            continue;
        };
        match &summary.end {
            RunEnd::Completed(out) => {
                print::tag_block("output", &out.value.to_string());
                match &out.origin {
                    OutputOrigin::Message => print::tag("origin", "final assistant message"),
                    OutputOrigin::ToolResults { call_ids } => {
                        print::tag("origin", &format!("tool results {call_ids:?}"))
                    }
                    _ => print::tag("origin", "other"),
                }
                if let Some(guardrail) = &out.rewritten_by {
                    print::tag("rewritten_by", guardrail);
                }
            }
            RunEnd::Interrupted { interruptions, .. } => {
                print::tag("interrupted", &format!("{} pending", interruptions.len()))
            }
            RunEnd::Cancelled => print::tag("cancelled", ""),
            RunEnd::Failed(failure) => print::tag(
                "failed",
                &format!("{:?}: {}", failure.kind, failure.message),
            ),
            _ => print::tag("ended", summary.end.name()),
        }
        print::tag(
            "usage",
            &format!(
                "{} in / {} out, {} turn(s), agent {}",
                summary.usage.input_tokens,
                summary.usage.output_tokens,
                summary.turns,
                summary.last_agent_name
            ),
        );
        break;
    }

    Ok(())
}
