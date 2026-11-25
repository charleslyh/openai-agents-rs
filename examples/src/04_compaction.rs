//! Context compaction
//!
//! Shows how to keep a long conversation within a bounded context:
//! * `CompactingSession` wraps another session and, once the history passes a trigger, replaces
//!   old exchanges with a model-written summary. The newest exchange(s) stay verbatim.
//! * The agent code does not change; it only receives a different `Session`.
//! * A logging `Summarizer` wrapper prints `[compacting]` / `[compacted]` when a compaction really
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

use common::print;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use opai_agents::{
    async_trait, Agent, AgentsError, CompactingSession, InMemorySession, ModelSummarizer,
    RunOptions, Runner, Session, Summarizer, Usage,
};
use serde_json::Value;

/// Reports a compaction as it happens, by wrapping the summarizer that writes the notes.
///
/// `CompactingSession` calls `summarize` only after the trigger fires and only when there are
/// exchanges older than `keep_recent_exchanges` to fold, so one call starts one compaction. The
/// `[compacting]` block goes out before the model call; `[compacted]` follows with the full notes
/// in the same layout only when it succeeded. `usage` is forwarded so
/// `CompactingSession::summarizer_usage` still accounts for the extra model call.
struct LoggingSummarizer {
    inner: Arc<dyn Summarizer>,
    started: AtomicUsize,
}

impl LoggingSummarizer {
    fn new(inner: Arc<dyn Summarizer>) -> Self {
        Self {
            inner,
            started: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl Summarizer for LoggingSummarizer {
    async fn summarize(
        &self,
        previous_summary: Option<&str>,
        items: &[Value],
    ) -> Result<String, AgentsError> {
        let round = self.started.fetch_add(1, Ordering::Relaxed) + 1;
        print::tag_block(
            "compacting",
            &format!("#{round}: {} older items", items.len()),
        );
        let notes = self.inner.summarize(previous_summary, items).await?;
        print::tag_block("compacted", &notes);
        Ok(notes)
    }

    fn usage(&self) -> Usage {
        self.inner.usage()
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One model plays both roles (answering and summarizing); a cheaper one would also do for
    // the summarizer.
    let model = common::model()?;
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(Arc::clone(&model));

    // The store holds the full history; `CompactingSession` decides when to fold it.
    let store = InMemorySession::shared("compaction-demo");

    // The trigger is set low so a compaction shows up within four runs.
    let inner = ModelSummarizer::new(model);
    let summarizer = Arc::new(LoggingSummarizer::new(Arc::new(inner)));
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
        let options = RunOptions::new().session(Arc::clone(&session));
        print::user(input);
        let result = Runner::run(&agent, input, options).await?;
        print::run_result(&result);
    }
    Ok(())
}
