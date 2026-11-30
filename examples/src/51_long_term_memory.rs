//! Moving context out of the conversation: offloaded tool outputs and long-term facts
//! (Rust-only)
//!
//! Two ways to keep something without keeping it in the prompt:
//!
//! * **Offloaded tool outputs.** `OffloadToolOutputs` stores the full text of an old, bulky tool
//!   output in a `BlobStore` and leaves a preview with a reference. `offload_capability` gives the
//!   model a `read_offloaded` tool to read any part back. Unlike `ToolOutputTrimmer`, nothing is
//!   lost. The reducer and the tool share a *namespace* (here the session id), so one conversation
//!   cannot read another's outputs. `FileBlobStore` (feature `sessions`) keeps them on disk.
//! * **Long-term facts.** `FactMemorySession` extracts short facts from what the *user* says after
//!   each save, and `FactRecall` puts the relevant ones into the instructions of later model
//!   calls, in any conversation of the same scope (here a user id). Tool output is never a source.
//!   `FactMemory` lists, forgets and clears facts, so the user can see and delete what is kept.
//!
//! The extractor is `ModelFactExtractor::new(model)`, which costs one model call per save.
//!
//! Observe: Section 1: the old bulky tool output is replaced by a preview and a reference, and
//!   `read_offloaded` brings the needed part back. Section 2: the `[remembered]` block lists the
//!   extracted facts, the instructions of the model call in the new conversation contain them, and
//!   `forget_all` ends with `0 facts left`.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example long_term_memory
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::{
    offload_capability, Agent, CompactingSession, FactMemory, FactMemorySession, FactRecall,
    InMemoryBlobStore, InMemoryFactStore, InMemorySession, ModelFactExtractor, ModelOptions,
    OffloadToolOutputs, RunHooks, RunOptions, Runner, Session,
};
use serde_json::json;

async fn offloading() -> Result<(), Box<dyn std::error::Error>> {
    print::tag("section", "offloaded tool outputs");
    let blobs = InMemoryBlobStore::shared();
    let store = InMemorySession::shared("chat-1");

    // An earlier part of the conversation had a bulky tool output.
    let log = format!(
        "{}\nERROR code 42 in module billing\n{}",
        "ok\n".repeat(2_000),
        "ok\n".repeat(2_000)
    );
    store
        .add_items(vec![
            json!({"role": "user", "content": "check the logs"}),
            json!({"type": "function_call", "call_id": "c1", "name": "read_log", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": log}),
            json!({"role": "user", "content": "thanks"}),
            json!({"role": "user", "content": "one more thing"}),
        ])
        .await?;

    // Mount the reducer on the stored history: once past the trigger, old outputs move out.
    let session = CompactingSession::with_reducer(
        store.clone(),
        Arc::new(OffloadToolOutputs::new(blobs.clone(), "chat-1").recent_exchanges(2)),
    )
    .trigger_items(1)
    .shared();
    session
        .add_items(vec![json!({"role": "user", "content": "next question"})])
        .await?;

    let note = store.get_items(None).await?[2]["output"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    print::tag_block(
        "history now holds",
        &note.lines().take(2).collect::<Vec<_>>().join("\n"),
    );

    // The model reads the part it needs: the history holds a preview and a reference, and
    // `read_offloaded` takes that reference with an offset and a length.
    let agent = Agent::new("Assistant")
        .instructions(
            "When an old tool output was offloaded, use read_offloaded to read the part you need.",
        )
        .model(common::model()?)
        .model_settings(common::model_settings())
        .capability(offload_capability(blobs, "chat-1"));
    let result = Runner::run(
        &agent,
        "what was the error in the log?",
        RunOptions::new().session(session),
    )
    .await?;
    print::run_items(&result);
    Ok(())
}

async fn long_term_facts() -> Result<(), Box<dyn std::error::Error>> {
    print::tag("section", "long-term facts");
    let memory = FactMemory::new(
        InMemoryFactStore::shared(),
        Arc::new(ModelFactExtractor::new(common::model()?)),
        "user-1", // the scope: one person's facts, kept apart from everyone else's
    )
    .shared();

    let with_recall = |session: Arc<dyn Session>| {
        let mut options = RunOptions::new().session(session);
        options.run_config.model = ModelOptions::new().middleware(FactRecall::new(memory.clone()));
        options
    };

    // Conversation one: the user says something worth keeping. The save triggers extraction.
    let agent = Agent::new("Assistant")
        .instructions("Be helpful.")
        .model(common::model()?)
        .model_settings(common::model_settings());
    let first: Arc<dyn Session> =
        FactMemorySession::new(InMemorySession::shared("chat-1"), memory.clone()).shared();
    Runner::run(
        &agent,
        "I work on a Rust project. Please answer in Chinese.",
        with_recall(first),
    )
    .await?;
    let remembered: Vec<String> = memory
        .list()
        .await?
        .into_iter()
        .map(|fact| format!("- {}", fact.text))
        .collect();
    print::tag_block("remembered", &remembered.join("\n"));

    // Conversation two, a different session: the facts are in the instructions.
    let trace = Trace::new();
    let agent = Agent::new("Assistant")
        .instructions("Be helpful.")
        .model(common::model()?)
        .model_settings(common::model_settings());
    let second: Arc<dyn Session> = InMemorySession::shared("chat-2");
    let options = with_recall(second).hooks(trace.clone() as Arc<dyn RunHooks>);
    let result = Runner::run(&agent, "How do I read a file?", options).await?;
    print::tag_block(
        "instructions of the model call in the new conversation",
        &trace.calls()[0].instructions,
    );
    print::run_items(&result);

    // The user can delete what is kept.
    memory.forget_all().await?;
    print::tag(
        "forget_all",
        &format!("{} facts left", memory.list().await?.len()),
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    offloading().await?;
    long_term_facts().await
}
