//! Context reducers: build a strategy from small parts (Rust-only)
//!
//! A `ContextReducer` turns a history into a shorter one and reports what it did. The ready-made
//! ones fall into three families, and `ChainReducer` runs any mix of them in order:
//!
//! * **Rewrite**: `ToolOutputTrimmer` shortens bulky tool outputs of older exchanges.
//! * **Drop**: `ContextWindowTrimmer` (a token or exchange *budget*) and `HeadTail` (a fixed first
//!   N / last M *count*) keep whole exchanges only -- same family, different knob. Your own rule
//!   is one small `ExchangeSelector`; `DropExchanges` makes it a reducer and keeps tool calls with
//!   their outputs, pinned messages and the latest exchange for you. Nothing here tells the model
//!   anything was dropped, unlike Summarize below.
//! * **Summarize**: `Summarize` turns any `Summarizer` into a reducer. It costs a model call
//!   whenever it has something to summarize, so put it last in a chain, after the free ones --
//!   `why_free_steps_go_first` below shows what that saves, without paying for it twice to prove
//!   it.
//!
//! These are small parts on purpose: `active_policy()` assembles three named, swappable
//! strategies from them (`free_only`, `budget`, `balanced`), picked by one environment variable,
//! `REDUCER_POLICY`.
//! Changing that one variable changes what every mounting point below does, with no other line
//! touched -- that is the actual payoff of building a strategy from parts instead of one fixed
//! algorithm. `04_compaction` shows the equivalent swap on its own axis: which `Summarizer` writes
//! the notes, picked by `COMPACTION_NOTES`.
//!
//! Where a reducer runs is a separate choice from which one, and the two layers compose -- using
//! one does not rule out the other:
//!
//! * **Call layer**: `RunOptions.input_filter` (built from `reducer_filter`) runs before every
//!   model call this run makes and rewrites only what that call sends. The session is never
//!   touched, so the next call sees the full history again and re-reduces it from scratch.
//! * **Store layer**: `CompactingSession::with_reducer` rewrites the *stored* history once it
//!   passes a trigger, and that rewrite is permanent -- the next read only ever sees the shrunk
//!   version. `04_compaction` shows this same store-layer mechanism with a `Summarizer` instead of
//!   a `ContextReducer`; it is not repeated here.
//!
//! The last section runs both layers at once, with the *same* active policy mounted on each: a
//! `CompactingSession` keeps what is stored from growing forever, while the identical strategy
//! also caps what this run's own calls send on top of whatever the store already shrank to.
//!
//! The history is made up. With the default policy (`free_only`) nothing here costs a model call
//! except `family_comparison`'s one `summarize` case; set `REDUCER_POLICY=balanced` to see the
//! paid step mounted at both layers too (up to 2 more real calls).
//!
//! Observe: `family_comparison` prints items in and out for each family. `why_free_steps_go_first`
//!   prints the token count the paid step would read in each order, computed without running it
//!   twice. `[policy]` names the active one. `[per call]` and `[stored + per call]` report real
//!   counts read from the requests the run actually sent, not computed ahead of time.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`,
//! `REDUCER_POLICY` (`free_only` | `budget` | `balanced`, default `free_only`).
//!
//! ```bash
//! cargo run -p opai-agents-examples --example context_reducers
//! REDUCER_POLICY=balanced cargo run -p opai-agents-examples --example context_reducers
//! ```

mod common;

use common::model_calls::Trace;
use common::print;

use std::sync::Arc;

use opai_agents::{
    default_token_counter, reducer_filter, Agent, AgentsError, ChainReducer, CompactingSession,
    ContextReducer, ContextWindowTrimmer, DropExchanges, ExchangeSelector, HeadTail,
    InMemorySession, ModelSummarizer, ReduceInput, ReduceReport, RunHooks, RunOptions, Runner,
    SelectionView, Session, Summarize, Summarizer, ToolOutputTrimmer,
};
use serde_json::{json, Value};

const QUESTION: &str = "Summarize what we discussed in one sentence.";

/// A made-up conversation of six exchanges; every other one has a bulky tool output.
fn history() -> Vec<Value> {
    let mut items = vec![json!({"role": "system", "content": "Answer briefly."})];
    for i in 0..6 {
        items.push(json!({"role": "user", "content": format!("question {i}")}));
        items.push(json!({"type": "function_call", "call_id": format!("c{i}"),
                          "name": "search", "arguments": "{}"}));
        items.push(
            json!({"type": "function_call_output", "call_id": format!("c{i}"),
                          "output": "result ".repeat(if i % 2 == 0 { 300 } else { 5 })}),
        );
        items.push(json!({"role": "assistant", "content": format!("answer {i}")}));
    }
    items
}

/// Your own drop rule: keep only the cheap exchanges. The
/// skeleton still keeps the latest exchange and never separates a call from its output.
struct KeepSmallOnes {
    max_tokens: usize,
}

impl ExchangeSelector for KeepSmallOnes {
    fn name(&self) -> &str {
        "keep_small_ones"
    }

    fn select(&self, view: &SelectionView<'_>) -> Vec<usize> {
        (0..view.exchanges.len())
            .filter(|&i| view.costs[i] <= self.max_tokens)
            .collect()
    }
}

fn show(label: &str, items: &[Value], report: &ReduceReport) {
    print::note(&format!(
        "{label:<22} items {:>2}  tokens {:>5} -> {:>5}  dropped exchanges {}  summarized {}",
        items.len(),
        report.tokens_before,
        report.tokens_after,
        report.dropped_exchanges,
        report.summarized,
    ));
}

/// Run one reducer over `items` and print what changed. Offline: a `ContextReducer` is called
/// directly here to compare the families side by side, not through a run.
async fn reduce(
    label: &str,
    reducer: &dyn ContextReducer,
    items: &[Value],
) -> Result<(), AgentsError> {
    let counter = default_token_counter();
    let outcome = reducer
        .reduce(ReduceInput {
            items,
            reserved_tokens: 0,
            counter: &counter,
        })
        .await?;
    show(label, &outcome.items, &outcome.report);
    Ok(())
}

/// Each family's effect alone, on the same input, so you can compare their shapes before
/// assembling a policy from them. Costs one real model call: the `summarize` case.
async fn family_comparison(
    items: &[Value],
    summarizer: Arc<dyn Summarizer>,
) -> Result<(), Box<dyn std::error::Error>> {
    reduce("tool output trimmer", &ToolOutputTrimmer::new(), items).await?;
    reduce(
        "context window (tokens)",
        &ContextWindowTrimmer::new().max_tokens(400),
        items,
    )
    .await?;
    reduce("head 1 + tail 2", &HeadTail::new(1, 2), items).await?;
    reduce(
        "your own selector",
        &DropExchanges::new(KeepSmallOnes { max_tokens: 100 }),
        items,
    )
    .await?;
    reduce(
        "summarize",
        &Summarize::new(summarizer).keep_recent_exchanges(2),
        items,
    )
    .await?;
    Ok(())
}

/// What the paid step in `active_policy()`'s `"balanced"` arm would read in each order -- proving
/// "free steps first" without running `Summarize` twice to show it. Free: `Summarize` is never
/// invoked here.
async fn why_free_steps_go_first(items: &[Value]) -> Result<(), AgentsError> {
    let counter = default_token_counter();
    let raw_tokens: usize = items.iter().map(|item| counter(item)).sum();

    let free_steps = ChainReducer::new(vec![
        Arc::new(ToolOutputTrimmer::new()),
        Arc::new(HeadTail::new(1, 3)),
    ]);
    let after_free_steps = free_steps
        .reduce(ReduceInput {
            items,
            reserved_tokens: 0,
            counter: &counter,
        })
        .await?;

    print::note(&format!(
        "the paid step would read {:>5} tokens running last, {:>5} tokens running first",
        after_free_steps.report.tokens_after, raw_tokens,
    ));
    Ok(())
}

/// The active policy: one of three named, swappable strategies assembled from the same small
/// parts. Picking one, via `REDUCER_POLICY`, is the whole configuration surface for every
/// mounting point below -- nothing else about them changes when you swap it. An unset or
/// unrecognized value is `free_only`, so a plain run of this example costs only the one model
/// call `family_comparison` already made above.
fn active_policy(summarizer: Arc<dyn Summarizer>) -> (&'static str, Arc<dyn ContextReducer>) {
    match std::env::var("REDUCER_POLICY").as_deref() {
        // Zero cost, different shape: your own rule instead of a fixed head/tail count.
        Ok("budget") => (
            "budget",
            Arc::new(DropExchanges::new(KeepSmallOnes { max_tokens: 100 })),
        ),
        // The free steps first, so Summarize (the one paid step) reads as little as possible.
        Ok("balanced") => (
            "balanced",
            Arc::new(ChainReducer::new(vec![
                Arc::new(ToolOutputTrimmer::new()),
                Arc::new(HeadTail::new(1, 3)),
                Arc::new(Summarize::new(summarizer).keep_recent_exchanges(2)),
            ])),
        ),
        // Zero cost: shortens tool outputs, then keeps only the first and latest exchanges.
        // Also the fallback for an unset or unrecognized REDUCER_POLICY.
        _ => (
            "free_only",
            Arc::new(ChainReducer::new(vec![
                Arc::new(ToolOutputTrimmer::new()),
                Arc::new(HeadTail::new(1, 3)),
            ])),
        ),
    }
}

/// One real model call through `agent` under `options`, returning the item count that call's
/// request actually carried -- read back from the trace, not computed ahead of time.
async fn sent_item_count(
    agent: &Agent,
    options: RunOptions,
) -> Result<usize, Box<dyn std::error::Error>> {
    let trace = Trace::new();
    Runner::run(
        agent,
        QUESTION,
        options.hooks(Arc::clone(&trace) as Arc<dyn RunHooks>),
    )
    .await?;
    Ok(trace
        .calls()
        .first()
        .and_then(|call| call.input.as_array())
        .map_or(0, Vec::len))
}

/// `active` wired into a real run as `RunOptions.input_filter`, the way you would actually use it
/// -- not called directly.
///
/// It runs before every model call this run makes and rewrites only what that call sends; the
/// session it reads from is never touched, so a second run against the same session would see the
/// full history again and re-reduce it from scratch.
async fn per_call_filter_in_a_real_run(
    items: &[Value],
    active: Arc<dyn ContextReducer>,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = InMemorySession::shared("reducer-filter-demo");
    store.add_items(items.to_vec()).await?;

    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());
    let options = RunOptions::new()
        .session(store.clone())
        .model_input_filter(reducer_filter(active));
    let sent = sent_item_count(&agent, options).await?;

    print::tag(
        "per call",
        &format!(
            "the model call sent {sent} items; the session still holds {}",
            store.get_items(None).await?.len()
        ),
    );
    Ok(())
}

/// The store layer and the call layer stacked in one run, with the *same* active policy mounted on
/// each: using `CompactingSession` does not rule out also setting an `input_filter`, because they
/// operate on different things and nothing stops one reducer serving both.
///
/// `CompactingSession::with_reducer` keeps the *stored* history from growing without bound; the
/// `input_filter` set here on top of it additionally reduces what *this run's* calls send, however
/// large the already-compacted store still is. With `REDUCER_POLICY=balanced` the active policy
/// includes `Summarize`, so it may run here at write time (compacting the store) and again at call
/// time (filtering what is sent) -- that duplication is the trade-off of reusing one policy
/// everywhere instead of hand-tuning each mounting point.
async fn compaction_and_filter_together(
    items: &[Value],
    active: Arc<dyn ContextReducer>,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = InMemorySession::shared("compaction-plus-filter-demo");
    let compacting = CompactingSession::with_reducer(store.clone(), Arc::clone(&active))
        .trigger_items(10)
        .shared();
    // Over the trigger: this write compacts the store immediately.
    compacting.add_items(items.to_vec()).await?;

    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model(common::model()?)
        .model_settings(common::model_settings());
    let options = RunOptions::new()
        .session(Arc::clone(&compacting) as Arc<dyn Session>)
        .model_input_filter(reducer_filter(active));
    let sent = sent_item_count(&agent, options).await?;

    print::tag(
        "stored + per call",
        &format!(
            "stored history after compaction: {} items; this call additionally sent {sent}",
            store.get_items(None).await?.len()
        ),
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let items = history();
    print::tag("input", &format!("{} items", items.len()));

    let summarizer: Arc<dyn Summarizer> = Arc::new(ModelSummarizer::new(common::model()?));
    family_comparison(&items, Arc::clone(&summarizer)).await?;
    why_free_steps_go_first(&items).await?;

    let (policy_name, active) = active_policy(summarizer);
    print::tag("policy", &format!("REDUCER_POLICY={policy_name}"));

    per_call_filter_in_a_real_run(&items, Arc::clone(&active)).await?;
    compaction_and_filter_together(&items, active).await?;
    Ok(())
}
