//! Context compaction
//!
//! Web demo checklist: "Context compaction".
//!
//! `CompactingSession` wraps a session store. Once the stored history passes a trigger, old
//! exchanges are replaced by a model-written summary; the most recent exchanges stay word for word.
//!
//! A compaction is logged in two steps: `[compacting]` when the summary call starts, and
//! `[compacted]` with the complete notes when it succeeds. Both use the `[user]` layout -- a tag
//! header followed by an indented text block -- so nothing is folded or cut. The session calls the
//! summarizer only when a trigger fired and there are old exchanges to fold, so these blocks mark
//! a real compaction, not a `<conversation_summary>` marker found in the stored items after every
//! run. They land while the run is being saved, i.e. before the answer is printed.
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
    // The same model serves two roles here: it answers the user and it writes the summaries.
    // Use a cheaper model for `ModelSummarizer` if you like.
    let model = common::model()?;
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(Arc::clone(&model));

    // `CompactingSession` wraps any other session (the `store`) and shrinks it: when the history
    // grows past a limit, older exchanges are replaced by a model-written summary. The agent code
    // does not change; it just receives a different `Session`.
    let store = InMemorySession::shared("compaction-demo");

    // Kept low so the compaction shows up within a few runs. The logging wrapper is the only
    // observer: it reports the compaction itself, not a marker found in the store afterwards.
    let inner = ModelSummarizer::new(model);
    let summarizer = Arc::new(LoggingSummarizer::new(Arc::new(inner)));
    let session: Arc<dyn Session> = CompactingSession::new(store.clone(), summarizer)
        .trigger_items(6)
        // The newest exchange(s) stay verbatim, so the model keeps exact wording where it matters.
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

        // A snapshot of what the store keeps. Compaction itself is reported by the summarizer
        // when it happens; this count never decides whether one occurred.
        let stored = store.get_items(None).await?.len();
        print::note(&format!("stored items: {stored}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stands in for the model, so the trigger (not a provider) decides when a log is written.
    struct StubSummarizer;

    #[async_trait]
    impl Summarizer for StubSummarizer {
        async fn summarize(
            &self,
            _previous: Option<&str>,
            items: &[Value],
        ) -> Result<String, AgentsError> {
            Ok(format!(
                "{} items condensed\nNotes carried forward",
                items.len()
            ))
        }
    }

    fn exchange(label: &str) -> Vec<Value> {
        vec![
            serde_json::json!({"role": "user", "content": format!("{label}?")}),
            serde_json::json!({"role": "assistant", "content": label}),
        ]
    }

    #[tokio::test]
    async fn the_log_follows_the_compaction_not_every_write() {
        let store = InMemorySession::shared("s");
        let observer = Arc::new(LoggingSummarizer::new(Arc::new(StubSummarizer)));
        let session = CompactingSession::new(store, observer.clone())
            .trigger_items(4)
            .keep_recent_exchanges(1);

        session.add_items(exchange("one")).await.unwrap();
        session.add_items(exchange("two")).await.unwrap();
        assert_eq!(
            observer.started.load(Ordering::Relaxed),
            0,
            "below the trigger"
        );

        session.add_items(exchange("three")).await.unwrap();
        assert_eq!(
            observer.started.load(Ordering::Relaxed),
            1,
            "one compaction started"
        );
    }
}
