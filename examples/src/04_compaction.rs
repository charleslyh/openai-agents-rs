//! Context compaction
//!
//! Shows how to keep a long conversation within a bounded context:
//! * `CompactingSession` wraps another session and, once the history passes a trigger, replaces
//!   old exchanges with a model-written summary. The newest exchange(s) stay verbatim.
//! * The agent code does not change; it only receives a different `Session`.
//! * `ModelSummarizer::hooks` reports `[compacting]` / `[compacted]` when a compaction really
//!   happens, so you can see when it fires. Both appear while the run is saved, before the answer.
//!
//! Observe: On the third or fourth run a `[compacting]` block appears, then `[compacted]` with the
//!   summary notes, before that run's answer. The last question is answered from the summary plus
//!   the newest exchange. No block means the trigger was not reached.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example compaction
//! ```

mod common;

use common::narrator::Narrator;
use common::print;

use std::sync::Arc;

use opai_agents::{
    async_trait, Agent, AgentsError, CompactingSession, InMemorySession, ModelSummarizer,
    RunOptions, Runner, Session, SummarizerHooks,
};

/// Reports a compaction as it happens, straight from the summarizer.
///
/// `CompactingSession` calls the summarizer only after the trigger fires and only when there are
/// exchanges older than `keep_recent_exchanges` to fold, so one call starts one compaction. The
/// `[compacting]` block goes out before the model call; `[compacted]` follows with the full notes
/// in the same layout only when it succeeded.
#[derive(Default)]
struct CompactionLog;

#[async_trait]
impl SummarizerHooks for CompactionLog {
    async fn on_summarize_start(&self, items: usize, _previous_summary: Option<&str>) {
        print::tag_block("compacting", &format!("{} older items", items));
    }

    async fn on_summarize_end(&self, outcome: Result<&str, &AgentsError>) {
        match outcome {
            Ok(notes) => print::tag_block("compacted", notes),
            Err(error) => print::tag_block("compaction failed", &error.to_string()),
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // The store holds the full history; `CompactingSession` decides when to fold it.
    let store = InMemorySession::shared("compaction-demo");

    // The trigger is set low so a compaction shows up within four runs.
    let summarizer =
        Arc::new(ModelSummarizer::new(common::model()?).hooks(Arc::new(CompactionLog)));
    let session: Arc<dyn Session> = CompactingSession::new(store.clone(), summarizer)
        .trigger_items(6)
        // Recent turns stay word for word; only older ones are summarized.
        .keep_recent_exchanges(1)
        .shared();

    for input in [
        "Name one famous lighthouse.",
        "Name one famous bridge.",
        "Name one famous tower.",
        "What did we talk about?",
    ] {
        Runner::run(
            &agent,
            input,
            RunOptions::new()
                .hooks(Narrator::new())
                .session(Arc::clone(&session)),
        )
        .await?;
    }
    Ok(())
}
