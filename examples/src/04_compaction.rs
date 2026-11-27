//! Context compaction
//!
//! Shows how to keep a long conversation within a bounded context:
//! * `CompactingSession` wraps another session and, once the history passes a trigger, replaces
//!   old exchanges with a model-written summary. The newest exchange(s) stay verbatim.
//! * The agent code does not change; it only receives a different `Session`.
//! * `ModelSummarizer::hooks` reports `[compacting]` when a compaction starts and `[compacted]`
//!   with the notes it wrote, so you can see when it fires and what it produced.
//! * `[model input]`, printed from `RunHooks::on_llm_start`, is the real proof: it is the exact
//!   item list *that* run sends to the model, read back from the same `input_items` the model
//!   request carries.
//!
//! Compaction happens when a run's exchange is *saved*, not when it is read, so it can only
//! shrink the *next* run's input — the run that triggers it still sees the full history. That is
//! why there are five questions, not four: the fourth is where the trigger fires (`[compacting]` /
//! `[compacted]` appear after its answer), and the fifth is the one whose `[model input]` actually
//! shows the shrunk history, proving the summary reached a real model call rather than just a log.
//!
//! Observe: `[model input]` grows for the first four runs (run 4's still shows every raw exchange,
//!   because the trigger fires *after* that run reads its input). Then `[compacting]` /
//!   `[compacted]` appear while run 4 is saved. Run 5's `[model input]` is short again: a `[user]`
//!   item whose text starts with `<conversation_summary>` (the notes `[compacted]` showed),
//!   followed by the one kept exchange and the new question — direct evidence the summary replaced
//!   the old items in a request that was actually sent.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example compaction
//! ```

mod common;

use common::print;

use std::sync::Arc;

use opai_agents::{
    async_trait, Agent, AgentsError, CompactingSession, FunctionTool, InMemorySession,
    ModelSettings, ModelSummarizer, RunContextWrapper, RunHooks, RunOptions, Runner, Session,
    SummarizerHooks,
};
use serde_json::Value;

/// Reports a compaction as it happens, straight from the summarizer: when it starts and the
/// notes it wrote. This is the input side — what the summarizer folded — not what the next model
/// call actually receives; see [`ModelInputLog`] for that.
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

/// Prints the exact items a model call is about to receive.
///
/// `on_llm_start` fires with the same `input_items` the model request carries, after the session
/// has already supplied the stored history — summary item included, once one exists. This is the
/// one place that proves what a run actually sent, as opposed to what `CompactionLog` reports was
/// folded or written.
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
        print::tag_block("model input", &render_items(input_items));
    }
}

/// One `[role] text` line per item — the same Responses-format JSON a model request carries, read
/// back for a human instead of sent to a model.
fn render_items(items: &[Value]) -> String {
    items
        .iter()
        .map(|item| {
            let role = item["role"]
                .as_str()
                .or_else(|| item["type"].as_str())
                .unwrap_or("?");
            format!("[{role}] {}", print::item_text(item))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Answer in one short sentence.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    // The store holds the full history; `CompactingSession` decides when to fold it.
    let store = InMemorySession::shared("compaction-demo");

    let summarizer =
        Arc::new(ModelSummarizer::new(common::model()?).hooks(Arc::new(CompactionLog)));

    let session: Arc<dyn Session> = CompactingSession::new(store.clone(), summarizer)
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
