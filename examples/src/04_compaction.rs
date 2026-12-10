//! Context compaction
//!
//! Shows how to keep a long conversation within a bounded context:
//! * `CompactingSession` wraps another session and, once the history passes a trigger, replaces
//!   old exchanges with a model-written summary. The newest exchange(s) stay verbatim.
//! * The agent code does not change; it only receives a different `Session`.
//!
//! The notes themselves are a swappable policy, not a hardcoded one: `summarizer()` below picks
//! `ModelSummarizer::new` (free text) or `::structured` (fixed sections: goal, done, decisions,
//! facts, open items) from one environment variable, with every other line -- trigger, hooks, the
//! loop -- unchanged. That is the whole surface for changing what compaction writes.
//!
//! Two hooks, for two different jobs you would reach for in production, not two views of the
//! same event:
//! * `ModelSummarizer::hooks` (`CompactionLog`, a `SummarizerHooks`) is for watching the
//!   summarizer itself: did it fire, and is the summary it wrote actually usable? A summary that
//!   silently drops something important is a real failure mode worth monitoring for, and this is
//!   the only hook that sees the model-written notes directly.
//! * `RunOptions::hooks` (`ModelInputLog`, a `RunHooks`) is for a different question:
//!   regardless of what the summarizer *reported*, what did this run actually *send* to the
//!   model? This is what you would wire up to confirm compaction is really keeping requests
//!   inside your token budget, independent of whether the summarizer's own log is trustworthy.
//!
//! Compaction happens when a run's exchange is *saved*, not when it is read, so it can only
//! shrink the *next* run's input — the run that triggers it still sees the full history. That is
//! why there are five questions, not four: the fourth is where the trigger fires (`[compacting]` /
//! `[compacted]` appear after its answer), and the fifth is where `[model input]` shows the
//! shrunk history take effect.
//!
//! Observe: `[model input]` grows for the first four runs (run 4's still shows every raw exchange,
//!   because the trigger fires *after* that run reads its input). Then `[compacting]` /
//!   `[compacted]` appear while run 4 is saved. Run 5's `[model input]` is short again: a `[user]`
//!   item whose text starts with `<conversation_summary>` (the notes `[compacted]` showed),
//!   followed by the one kept exchange and the new question.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`,
//! `COMPACTION_NOTES` (`free` | `structured`, default `free`).
//!
//! ```bash
//! cargo run -p opai-agents-examples --example compaction
//! ```

mod common;

use common::items;
use common::print;

use std::sync::Arc;

use opai_agents::{
    async_trait, Agent, AgentsError, CompactingSession, FunctionTool, InMemorySession,
    ModelSettings, ModelSummarizer, RunContextWrapper, RunHooks, RunOptions, Runner, Session,
    SummarizerHooks,
};
use serde_json::Value;

/// Watches the summarizer itself: when a compaction starts, and the notes it wrote.
///
/// Wire this up in production to catch a bad summary before it does damage -- e.g. alert if
/// `on_summarize_end` comes back `Err`, or log the notes somewhere you can audit them if a user
/// later asks "why did the agent forget what I said?".
struct CompactionLog;

#[async_trait]
impl SummarizerHooks for CompactionLog {
    async fn on_summarize_start(&self, items: &[Value], _previous_summary: Option<&str>) {
        print::tag_block("compacting", &format!("{} older items", items.len()));
    }

    async fn on_summarize_end(&self, outcome: Result<&str, &AgentsError>) {
        match outcome {
            Ok(notes) => print::tag_block("compacted", notes),
            Err(error) => print::tag_block("compaction failed", &error.to_string()),
        }
    }
}

/// Watches what a run actually sends the model, regardless of what the summarizer reported.
///
/// `on_llm_start` fires with the same `input_items` the model request carries, after the session
/// has already supplied the stored history — summary item included, once one exists. Wire this up
/// in production to confirm compaction is really keeping requests inside your token budget (or to
/// debug one that is not), without trusting the summarizer's own log of what it *meant* to do.
struct ModelInputLog;

#[async_trait]
impl RunHooks for ModelInputLog {
    async fn on_llm_start(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        _system_prompt: Option<&str>,
        input_items: &[Value],
        _model_settings: &ModelSettings,
        _tools: &[FunctionTool],
    ) {
        print::tag_block("model input", &items::lines(input_items));
    }
}

/// `ModelSummarizer::new` (free text) or `::structured` (fixed sections), picked by
/// `COMPACTION_NOTES`. This is the entire surface for changing what compaction writes: the
/// trigger, the hooks and the run loop below never change.
fn summarizer() -> Result<ModelSummarizer, Box<dyn std::error::Error>> {
    let model = common::model()?;
    let base = match std::env::var("COMPACTION_NOTES").as_deref() {
        Ok("structured") => ModelSummarizer::structured(model),
        _ => ModelSummarizer::new(model),
    };
    Ok(base.hooks(Arc::new(CompactionLog)))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // The store holds the full history; `CompactingSession` decides when to fold it.
    let store = InMemorySession::shared("compaction-demo");

    let session: Arc<dyn Session> = CompactingSession::new(store.clone(), Arc::new(summarizer()?))
        // The trigger is set low so a compaction shows up within the first four runs.
        .trigger_items(6)
        // Recent turns stay word for word; only older ones are summarized.
        .keep_recent_exchanges(1)
        .shared();

    for input in [
        "Name one famous lighthouse.",
        "Name one famous bridge.",
        "Name one famous tower.",
        "What did we talk about?",
        "Say that again, in one word.",
    ] {
        print::user(input);
        let result = Runner::run(
            &agent,
            input,
            RunOptions::new()
                .session(Arc::clone(&session))
                .hooks(Arc::new(ModelInputLog)),
        )
        .await?;
        print::run_items(&result);
    }
    Ok(())
}
