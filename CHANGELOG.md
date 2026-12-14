# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). 

## [Unreleased]

## [0.4.0] - 2026-12-14

### Added

- `RunResult::status() -> RunStatus` (`Completed`/`Interrupted`/`Cancelled`): the one place to
  classify a `RunResult` snapshot, with `RunStatus::name()` giving the wire name
  (`"completed"`/`"interrupted"`/`"cancelled"`). `RunResult::turns()`, `::output_origin()` and
  `::rewritten_by()` expose what `summary()` used to, directly on the result.
- `RunResult`, `RunState` and `InterruptSnapshot` share their heavy fields (`new_items`,
  `raw_responses`, `current_input_items`) through `Arc`, so `RunResult::to_state()` — called once
  per pause in a human-in-the-loop loop — no longer deep-copies the run's accumulated items and
  model responses; the clone is a reference-count bump. JSON serialization is unchanged
  (`Arc<Vec<T>>` serializes exactly like `Vec<T>`; `serde`'s `rc` feature is now enabled
  workspace-wide for this), and the `RunState` schema stays `openai-agents-rs/4`.
- `ToolFailureHandling::custom(closure)`: the constructor for the `Custom` variant, matching
  `NeedsResolution::dynamic` / `ToolEnabled::dynamic`. `ToolPolicy::on_failure` takes
  `impl Into<ToolFailureHandling>` like its sibling setters `.enabled` / `.needs_resolution`; see
  below for `FunctionTool`'s own setters picking up the same short names.
- `ContextReducer`: one trait for strategies that shorten a history, with `ReduceInput`,
  `ReduceOutcome` and `ReduceReport` (tokens before and after, dropped exchanges, summarized),
  and `ChainReducer` to run several in order.
- `reducer_filter` mounts a reducer as `call_model_input_filter`;
  `CompactingSession::with_reducer` mounts one on the stored history.
- `ExchangeSelector`, `select_exchanges` and `DropExchanges`: a drop strategy only says which
  exchanges stay, and the skeleton keeps tool call pairs, pinned items and the latest exchange.
  `ContextWindowTrimmer` and the new `HeadTail` are built on it.
- `Summarize` (any `Summarizer` as a reducer), `ModelSummarizer::structured` (notes in fixed
  sections) and `HierarchicalSummarizer` (condenses long notes again).
- `ToolOutputTrimmer` and `ContextWindowTrimmer` implement `ContextReducer`.
- `CompactionTrigger` is the trigger of `CompactingSession`, now reusable on its own.
- `ExchangeView` (was the private `SplitHistory`), `is_pinned`, `is_summary_item`,
  `summary_item` and `summary_text` are public, for writing a reducer.
- `reducer_contract` (feature `reducer-contract`): a test suite any reducer can run.
- `OffloadToolOutputs` moves the full text of old, bulky tool outputs to a `BlobStore` and leaves
  a preview and a reference; `offload_read_tool` / `offload_capability` let the model read any part
  back, from its own namespace only. `InMemoryBlobStore` is built in and `FileBlobStore` (in
  `opai-agents-sessions`) keeps one file per output. `core` now depends on `sha2` for the
  references.
- Long-term fact memory: `FactStore` (`InMemoryFactStore`, keyword search), `FactExtractor`
  (`ModelFactExtractor`), `FactMemory`, `FactMemorySession` (learns from each save, user messages
  only) and `FactRecall`, which adds relevant facts to each model call through
  `FactRecall::into_filter()` (a `CallModelInputFilter`; see the `ModelMiddleware` removal below).
- `SqliteFactStore` (feature `sqlite`): a persistent `FactStore`; facts are scoped, ordered by
  recency and bound as parameters.
- Examples `context_reducers` and `long_term_memory`.
- `#[derive(Setters)]` (`opai-agents-macros`): generates chain setters from field attributes, so a
  field and its setter are declared once. `#[setters(all)]` on the struct generates one for every
  field unless it says `#[setter(skip)]`; the default (`#[setters(only)]`) needs an explicit
  `#[setter]` per field. Four field styles cover what a hand-written setter used to:
  `#[setter(into)]` (`Option<T>` takes `impl Into<T>`, for a bare `&str` on `Option<String>`),
  `#[setter(exact)]` and `#[setter(some)]` (both keep `Arc<Concrete> -> Arc<dyn Trait>` unsizing
  coercion working, which a generic `impl Into<..>` parameter would otherwise disable), and
  `#[setter(push)]` (a `Vec<E>` field's setter appends one element instead of replacing the whole
  vector). `ModelSettings`, `ModelRetryBackoffSettings`, `TracingOptions`, `HandoffOptions`,
  `ToolOptions` and `RunOptions` are all built this way now; the local `setters!` macro that used
  to do the same for three of them is gone.

### Removed

- **Breaking:** `RunResult::is_interrupted()` and the public `RunResult::is_cancelled` field. Use
  `RunResult::status()` (`RunStatus::Interrupted` / `::Cancelled`) instead — the single
  classification replaces two separately-named checks that could disagree about priority.
- **Breaking:** `RunResult::summary()`, `RunSummary`, `RunEnd` and `FinalOutput`
  (`run_summary.rs`, deleted). `RunResult` already states the same facts (`final_output`,
  `interruptions`, `status()`, `output_origin()`, `rewritten_by()`, `turns()`, `usage`); the
  separate "summary" view existed only to paper over `RunResult` and `StreamEvent::RunCompleted`
  carrying different shapes, which the next entry fixes directly. `OutputOrigin`, `RunFailure` and
  `ErrorKind` move to `result.rs` with the same fields and behavior (`ErrorKind` gains
  `Cancelled`, see below).
- `opai_agents::run(instructions, input)` and the `zero_config` example. The entry point only
  wrapped `Agent::new`, `zero_config_options()` and `Runner::run`; build the agent yourself and pass
  `zero_config_options()?` as the options instead. The options constructor and provider discovery
  stay, because the scaffold templates use them.
- `FunctionTool::with_needs_resolution_fn`: a parallel setter that only wrapped a closure into
  `NeedsResolution::Dynamic`. Use `with_needs_resolution(NeedsResolution::dynamic(..))` — the
  single setter already accepts `impl Into<NeedsResolution>`, and the dynamic constructor belongs
  on the enum, matching `ToolEnabled::dynamic` / `with_is_enabled`.
- **Breaking:** `RunOptions::resolve_with` and `ToolResolver`. It resolved paused tool calls
  in-process through a callback, but it was a second mechanism for what `RunState::resolve` +
  `Runner::run_state` already does, could not survive a process restart (the callback and its
  captured state lived only on the run's task, not in the serializable `RunState`), and forced
  streamed runs to fail closed when a resolver was set. Replace a resolver with the explicit loop:
  `result.to_state()`, `state.resolve(&item, resolution)` for each pending call, then
  `Runner::run_state(&agent, state, options)` until the run is no longer `RunStatus::Interrupted`
  (see `examples/src/26_hitl.rs`, `examples/src/28_always_approve.rs`).
- **Breaking:** `RunOptions::with(value)` (generic context insert) and `RunOptions::tune(edit)`
  (an edit closure over `ModelSettings`) are gone. Use `RunOptions::insert_context(value)` — the
  name says what it does to `RunOptions::extensions`, and there is no longer a second, more
  generic spelling of the same insert. For `tune`, build the `ModelSettings` value and pass it to
  `.model_settings(..)`: `.model_settings(ModelSettings::default().temperature(0.2))` instead of
  `.tune(|s| s.temperature = Some(0.2))` — the chain setters `#[derive(Setters)]` generates make
  this no longer the closure's only job.
- **Breaking:** `RunConfig`, `ModelOptions`, `SessionOptions` and `ReasoningItemIdPolicy` are
  gone. `RunOptions` absorbs every field `RunConfig` held directly (it was a thin wrapper), so
  `options.run_config.model.*` / `.session.*` read as `options.*` on `RunOptions` itself:
  `ModelOptions`'s `model_ref`/`provider`/`settings`/`input_filter`/`reasoning_item_id_policy`
  become `RunOptions`'s `model_ref`/`model_provider`/`model_settings`/`model_input_filter` (the
  `model_` prefix now says they are all one topic) and `keep_reasoning_id: bool` (see below);
  `SessionOptions`'s `input_callback`/`session_settings` become `RunOptions::session_input_callback`
  / `::session_settings` directly. `ReasoningItemIdPolicy::Preserve`/`None` — the only two
  variants — collapse into that one `bool` (default `true`, same as `None`'s old meaning).
  `TracingConfig` (just `include_task_and_turn_spans: Option<bool>`, installed via
  `TracingOptions::config(TracingConfig { .. })`) is gone too; its one field is now
  `TracingOptions::include_task_and_turn_spans` directly. `tracing`/`handoff`/`tools` stay as
  `RunOptions` groups (`tools` renamed `tool_options`, see below); `ToolExecutionConfig`
  (`ToolOptions.execution: Option<ToolExecutionConfig>`, one field,
  `max_function_tool_concurrency`) is folded into `ToolOptions::max_concurrency` directly — the
  `max_function_tool_` prefix only existed because the field sat on a struct not specific to
  tools; the parent is already `ToolOptions`, so it would restate the parent.
- **Breaking:** `ModelMiddleware` removed (the trait, `RunOptions`'s `.middleware(..)` chain
  method, and the field it pushed onto). It duplicated `call_model_input_filter`
  (`RunOptions::model_input_filter`, already the Python-parity mechanism) as a Rust-only
  extension; `FactRecall::into_filter()` replaces the one built-in user. `ToolMiddleware` is
  renamed `ToolInterceptor` (`tool_middleware.rs` is `tool_interceptor.rs`), and
  `FunctionTool::with_middleware` is `with_interceptor`; a second call now replaces a tool's
  wrapper instead of stacking a new one around the first.
- **Breaking:** `McpConfig` renamed `McpSettings`, matching the existing `ModelSettings` /
  `SessionSettings` naming for a plain data value with no behavior.
- **Breaking:** `FunctionTool`'s setters are named after the field they assign, matching
  `ToolPolicy`'s existing `timeout` / `enabled` / `on_failure`: `with_tool_input_guardrails` /
  `with_tool_output_guardrails` / `with_timeout` / `with_timeout_behavior` /
  `with_timeout_error_function` / `with_failure_error_function` / `with_is_enabled` /
  `with_needs_resolution` are `input_guardrails` / `output_guardrails` / `timeout` /
  `timeout_behavior` / `timeout_message` / `on_failure` / `enabled` / `needs_resolution`.
- **Breaking:** `Handoff`'s setters, same rule: `with_input_filter` / `with_nest_handoff_history` /
  `with_is_enabled` / `with_on_handoff` / `with_on_handoff_input` / `with_tool_name` /
  `with_tool_description` are `input_filter` / `nest_handoff_history` / `enabled` / `on_handoff` /
  `on_handoff_input` / `tool_name` / `tool_description`. In both: `with_*` means composing a value
  or running a closure under a scope in the standard library, neither of which applies to a plain
  field assignment.
- **Breaking:** `Agent.model_name: Option<String>` is folded into `Agent.model: Option<ModelRef>`;
  the setter `.model(impl Into<ModelRef>)` takes a name, an instance, or a `ModelRef` directly,
  replacing the separate `.model(Arc<dyn Model>)` / `.model_name(impl Into<String>)`.
- **Breaking:** `ToolUseBehavior::StopAtTools`'s field `stop_at_tool_names` is `names` — the variant
  already says "tools".
- **Breaking:** `SummarizerHooks::on_summarize_start` takes `&[Value]` (the items actually being
  folded) instead of `usize` (their count), so a hook can inspect what is being summarized, not
  just how much.

### Changed

- **Breaking:** `StreamEvent::RunCompleted` now carries `Box<Result<RunResult, RunFailure>>`
  instead of `Box<RunSummary>`, matching the `Result<RunResult, AgentsError>` of `Runner::run`:
  `Ok(result)` for a run that produced a `RunResult` (completed, interrupted, or cooperatively
  cancelled via `CancelMode::AfterTurn` / `RunOptions::cancellation_token`, all identified with
  `result.status()`), `Err(failure)` for one that could not (a background task failure, or
  `CancelMode::Immediate` tearing the task down from outside it — new `ErrorKind::Cancelled`,
  distinct from a cooperative cancel's `Ok(RunResult)`). A consumer that only reads the event
  stream now shares one vocabulary with a returned run instead of a second, summary-shaped one.
- **Breaking:** `RunOptions.tools` is `tool_options` (field and chain method): `Agent::tools` is
  the tool list itself (`Vec<FunctionTool>`), `RunOptions::tools` was execution policy
  (concurrency, name-collision handling, error text) — same word, unrelated shape. `RunOptions`'s
  `hooks` and `model` keep their names; both mean the same thing on either receiver.
- **Breaking:** `.tracing(edit)`, `.handoff(edit)` and `.tools(edit)` took an edit closure
  (`impl FnOnce(&mut TracingOptions)`, etc.); they now take the whole replacement value directly
  (`.tracing(TracingOptions::default().workflow_name("x"))`, and `.tools` is `.tool_options` — see
  above). A single field is still reached by direct assignment
  (`options.tracing.workflow_name = Some(..)`); the chain setters `#[derive(Setters)]` now
  generates for `TracingOptions`/`HandoffOptions`/`ToolOptions` make the closure no longer the
  only way to build one of these values in one expression.
- **Breaking:** `RunOptions::input_filter(closure)` (an async closure,
  `Fn(CallModelData) -> Fut<Output = Result<ModelInputData, AgentsError>>`, wrapped into an
  `Arc<dyn Fn>` by the setter) is `RunOptions::model_input_filter(filter)`, taking an
  already-built `CallModelInputFilter` instead of wrapping one for you. Build the filter with
  `crate::context::input_filter(closure)` for a synchronous rewrite or `crate::reducer_filter(..)`
  for a `ContextReducer`, then pass the result; `HandoffOptions::input_filter` (a different,
  one-shot rewrite that runs once per handoff, not before every model call) is unaffected.
- `RunOptions`'s six chain methods that nothing called (`keep_reasoning_id`,
  `session_input_callback`, `session_settings`, `previous_response_id`, `conversation_id`,
  `error_handlers`) are removed; assign the field directly. The chain methods that remain
  (`max_turns`, `model`, `model_settings`, `model_input_filter`, `tracing`, `handoff`,
  `tool_options`, `runtime`, `cancellation_token`, `session`, `hooks`, `model_provider`,
  `input_guardrail`, `output_guardrail`) are now generated by `#[derive(Setters)]` rather than
  hand-written, with the same signatures and behavior (`input_guardrail`/`output_guardrail` append
  one guardrail; the other ten replace the whole value).

### Fixed

- `ToolOutputTrimmer` no longer trims an output it already shortened, which nested the notes when
  it ran twice over the same history.

## [0.3.0] - 2026-11-10

Collects the changes since 0.1.0; 0.2.0 was published before this section was cut, so it is
included here. Breaking changes are marked **breaking**.

### Breaking

- **breaking**: a nested `Agent::as_tool` run now inherits the outer run's user context
  (`RunOptions::context` / `RunOptions::with`) on the plain, resumed and streamed paths, so tools
  of the sub-agent can read the same dependencies. `AsToolConfig` has two new public fields:
  `inherit_context` (default `true`) and `context`. To keep the old isolated behavior, set
  `inherit_context: false` (or `.inherit_context(false)`); `.context(value)` gives the nested run
  only that value. The context may hold secrets that the sub-agent's tools can now read. A struct
  literal that does not end in `..Default::default()` needs the new fields. See D-043.
- **breaking**: `ToolOutputTrimmer::recent_turns`, `ContextWindowTrimmer::max_turns` and
  `CompactingSession::keep_recent_turns` are `recent_exchanges`, `max_exchanges` and
  `keep_recent_exchanges`. "Turn" now only means one iteration of the run loop; see
  `docs/TERMINOLOGY.md`.
- **breaking**: in `opai-agents-observability` the `conversation` module is `transcript`, and
  `ConversationHub`/`Event`/`Recorder`/`Sink`/`QueuedConversationSink` are `TranscriptHub`/`Event`/
  `Recorder`/`Sink`/`QueuedTranscriptSink`. They record what was said in one run, not a session;
  see `docs/TERMINOLOGY.md`.
- **breaking**: `opai-agents-sqlite` is merged into `opai-agents-sessions` behind its `sqlite`
  feature. `opai_agents::SqliteSession` and the facade feature `sqlite` are unchanged; code that
  named `opai_agents_sqlite::SqliteSession` should use `opai_agents_sessions::SqliteSession` with
  `features = ["sqlite"]`. The published `opai-agents-sqlite` 0.1.0 stays on crates.io and gets no
  new versions.
- **breaking**: `opai-agents-scaffold` lives in `tools/scaffold` and is no longer published. Install
  it with `cargo install --git https://github.com/charleslyh/openai-agents-rs opai-agents-scaffold`.
  The published SDK is now twelve crates.
- **breaking**: public enums that may grow are `#[non_exhaustive]`, and `ToolContext` is
  `#[non_exhaustive]` (build one with `ToolContext::new`).
- **breaking**: `opai_agents_core::session_contract` is behind the new `session-contract` feature
  (off by default). A backend that runs it enables the feature in its dev dependencies.
- **breaking**: `#[function_tool]` needs a description: a doc comment on the function or
  `description = "..."`. Without either it is now a compile error (it used to send the model an
  empty description).
- **breaking**: large error variants are boxed (`AgentsError` 264 to 48 bytes, `ModelError` 128 to
  32), and the `result_large_err` lint allow is gone.

- **breaking**: `AsToolConfig` has a new public field `on_stream`; a struct literal that does not end in
  `..Default::default()` needs it.

### Changed

- Every crate shares one version and one copy of each shared third-party dependency, declared in the
  root `Cargo.toml` (`[workspace.package]`, `[workspace.dependencies]`). `scripts/check_docs_drift.py`
  fails when the versions or the install snippets disagree. The workspace is now at `0.2.0`.

### Added

- `AsToolConfig::on_stream`: an agent used as a tool streams its nested run's events (`AgentToolStreamEvent`:
  the event, the nested agent's name, the tool name and call id) to a handler, including its
  handoffs and the leg after a nested approval. The tool's result is unchanged.
- MCP protocol 2026-07-28 (stateless): the client tries `server/discover` first and falls back to the
  `initialize` handshake for older servers. Requests carry the version, capabilities and client
  info in `_meta`; HTTP requests carry `Mcp-Method` and `Mcp-Name`; a server's `ttlMs` is honoured
  for the tool list. A reply that asks for more input (`input_required`) is reported as an error.
  Not implemented: `subscriptions/listen`, the tasks extension, `x-mcp-header`, `cacheScope`.
- Cooperative cancellation: `RunOptions::cancellation_token`, `ToolContext::cancellation()` and
  `is_cancelled()`, `RunResult::is_cancelled`. Tools already running finish; calls that had not
  started get a cancelled output. `teams` cancels a teammate through the same token.
- `FunctionTool::try_typed` and `ToolSpec::try_typed`, which return an error instead of panicking.
- `ScriptedModel` steps that panic or never return, for testing failure paths.
- `redis-tls` feature for `rediss://`; `scripts/publish.py` and `docs/RELEASING.md` for a paced,
  resumable crates.io release; `scripts/check_docs_drift.py`.

### Fixed

- `#[function_tool]` used only the first line of a multi-line doc comment as the description; it
  now uses all of it, like parameter docs and `#[derive(ToolMeta)]`.
- A panic in a streamed run's background task is reported as an error instead of a normal end.
- A panic in a tool, hook or guardrail becomes a tool error instead of unwinding through the run.

## [0.1.0] - 2026-10-21

First release on crates.io: 14 crates under the `opai-agents-*` names (facade: `opai-agents`).

### Changed

- Minimum Rust version lowered from 1.99 to **1.89**. The floor is the dependencies' (`uuid` needs
  1.89), not the SDK's; a new `msrv` CI job builds the published crates, tests included, with 1.89.
  The exception is the `postgres` feature, which needs 1.94 because `sqlx` 0.9 declares it.
  The MCP tests no longer use `AtomicUsize::try_update` (unstable before 1.95).
- The scaffold binary is now `cargo-opai`, so the command is `cargo opai new` (it was
  `cargo agents new`). `cargo-agents` is a different tool on crates.io; sharing its binary name would
  make `cargo install` refuse or overwrite it. `opai-agents-scaffold` is now publishable.

### Added

- New crate `opai-agents-teams` (X-025), behind the facade feature `teams`: a lead creates
  long-lived teammates from registered roles; they run in parallel, message each other, share a task
  list with atomic claims and dependencies, and stay inside a budget. Includes cooperative shutdown,
  panic isolation, approval and plan-approval bubbling to the lead, `TeamHooks` quality gates and
  team-rooted tracing. In-process only. See `docs/AGENT-TEAMS.md` and example `35_teams`.
- Live console: `ConsoleLink` sends spans and (opt-in) the conversation of each run to the new
  `opai-console` service in `tools/console`, which shows a waterfall next to prompts, replies and
  tool calls in the browser. Loopback only, token-protected. See example `31_console`.
- `ConversationHub` and `ConversationRecorder` in `opai-agents-observability` record a run's
  conversation on a channel separate from spans, with a `metadata_only()` mode.

### Changed

- Examples `cancel`, `settings` and `reasoning` are now numbered 32, 33 and 34.

### Fixed

- `OtelSink` keeps a span open from its start to its end, so child spans are real children in the
  OpenTelemetry trace instead of separate roots.
- Chat Completions and MCP streams no longer corrupt multi-byte characters (CJK text, emoji) that
  a network chunk boundary splits in two.
- Chat Completions streams that announce a message before a tool call no longer give both the same
  `output_index`.
- A Chat Completions request whose output JSON schema cannot be generated now fails instead of
  silently dropping `response_format`.
- A stdio MCP server that stops reading its input can no longer block `close()` forever.
- `CompactingSession` gives up on a summarizer that does not answer (`summarize_timeout`, default
  60 s) and pauses automatic compaction after a failure (`failure_cooldown`, default 60 s) instead
  of retrying at the end of every run.
- `InMemoryProcessor`, which is installed by default, is bounded (10 000 entries per collection,
  oldest dropped first) so a long-running process no longer grows without limit. Configure it with
  `InMemoryProcessor::with_capacity`.
- A poisoned lock no longer cascades into panics across the SDK.

### Changed

- **Security:** the MCP streamable-HTTP transport follows redirects only within the original origin
  (at most 5), so configured headers and request bodies never reach another host. It also sets a
  10 s connect timeout and a timeout on notifications and session close.
- `#[function_tool]` rejects unknown options at compile time. Previously a misspelt option compiled
  and was ignored.
- Streams that end without `response.completed` (Responses) or a `finish_reason` (Chat Completions)
  now log a warning, since the reply may be truncated.
- The agent loop is split into `run/turn_loop.rs`; behaviour is unchanged.
- **Breaking:** `RunConfig`'s flat fields are grouped into `model` / `tracing` / `session` /
  `handoff` / `tools` (`ModelOptions`, `TracingOptions`, ...): `config.model_settings` becomes
  `config.model.settings`, `config.workflow_name` becomes `config.tracing.workflow_name`, etc.
  `RunOptions` is `#[non_exhaustive]`; build it with `RunOptions::new()` and the chain methods
  (`.max_turns(..)`, `.temperature(..)`, `.reasoning(..)`, `.session(..)`, `.tune(..)`).
- **Breaking:** `ToolResult` is renamed `ToolOutput`; its `interruptions` / `nested_state` fields
  are no longer public. Use `ToolOutput::output` / `::interrupted`, `is_interrupted()`, `value()`.
- **Breaking:** `ModelSettings::reasoning` is a typed `Reasoning` instead of a JSON value:
  `Reasoning::effort(ReasoningEffort::High).with_summary(ReasoningSummary::Auto)`. Convert an
  existing value with `Reasoning::try_from(json!({...}))`.
- Chat Completions now sends `reasoning.effort` as `reasoning_effort`, as Python does. A request
  that also put `reasoning_effort` in `extra_args` now fails with the duplicate-key error.
- `default_provider()` returns an owned `Arc<dyn ModelProvider>`.
- **Security:** a resolution given through `RunState` (`approve`, `reject`, `resolve`,
  `provide_output`) applies only to a call with the same agent, tool and arguments as the paused
  call it answered; a call whose arguments changed pauses again instead of running.
- A paused `RunState` records a fingerprint of the agent graph; resuming it with agents whose
  names, tools or handoffs changed fails with a `UserError`. Call
  `RunState::allow_agent_graph_change()` to resume anyway.
- New crate `opai-agents-providers`: presets for DeepSeek, Gemini, Groq, OpenRouter, Anthropic and
  Ollama, `ProviderRegistry::from_env()` discovery, `prefix/model` routing with inference,
  a capability matrix and `UnsupportedCapability` (X-013).
- Requests a provider cannot honour are refused before they are sent: reasoning, a JSON schema,
  tool calls, parallel calls, `store`, images and PDFs, reported as `ModelError::Unsupported`
  naming the provider and the capability.
- A small model catalogue warns when a run names a retired model (and what to use instead), a
  superseded one, or an id that looks like a typo of a known one (X-014).
- `opai_agents::run(instructions, input)`: one line, provider and model taken from the
  environment. `AGENTS_OFFLINE=1` answers locally, so a project can be tried before any key
  exists. New `providers` feature on the facade (off by default) (X-015).
- `RunOptions::provider(..)` sets the provider that resolves a run's model names.
- `RunStateStore` (save / load / delete with a TTL) plus `RunStateMigration` and shared schema
  checks: the contract the file, Redis and Postgres backends implement (X-016).
- `opai_agents_core::session_contract`: the behaviour every `Session` backend must have, as a
  suite any backend can run in its own tests. `InMemorySession` and `SqliteSession` pass it
  (X-017).
- New crate `opai-agents-sessions` with `FileSession`: a conversation in a JSONL file, locked
  across processes, rewritten atomically. Session ids are validated (no path traversal, no
  symlinks), and it passes the contract above.
- `FileRunStateStore`: a paused run per file, signed with HMAC-SHA256 when `AGENTS_STATE_KEY` is
  set, with a TTL and a migration hook. A state edited outside the process fails to load instead
  of resuming.
- New crate `opai-agents-observability` with `BatchedProcessor`, a `TracingProcessor` that turns
  spans into JSON in the callback and hands them to a background thread through a bounded queue,
  so a slow or broken exporter costs the run nothing. A full queue drops the event and counts it
  (`dropped()`); `force_flush` waits at most 2 s (X-018).
- `ConsoleSink` and `JsonlSink`: where those events go, one JSON object per line.
- `Metrics` / `MetricsSink` over the same stream: turns, tool calls, tool failure rate, input and
  output tokens, and cost from a `PriceTable`. A model with no price counts as zero, never as an
  estimate.
- `TracingSink`: each span end becomes a `tracing` event under the target `opai_agents` (`DEBUG`,
  or `WARN` when the span failed; starts are `TRACE`), so `RUST_LOG=opai_agents=debug` shows a
  run next to the application's own logs. Events, not `tracing` spans: the export runs on a writer
  thread with no span entered, so `span_id` / `parent_id` are fields.
- `OtelSink` (`otel` feature): spans as OpenTelemetry spans, in whatever pipeline the process has
  installed. Only the OpenTelemetry API is depended on, so the exporter — OTLP or anything else —
  stays the application's choice. The SDK's span and parent ids travel as attributes, because the
  API assigns ids itself.
- A hand-written `impl Tool` is now buildable outside the SDK: `ToolSpec::new` / `ToolSpec::typed`
  and the `ToolPolicy` builders (`needs_resolution`, `enabled`, `timeout`, `timeout_behavior`,
  `on_failure`, `timeout_message`), plus `NeedsResolution::dynamic`. See
  `examples/src/11_structured_tool.rs` (X-023).
- `#[derive(ToolMeta)]` + `TypedTool` + `FunctionTool::from_typed(tool)` (X-024): a tool declared
  by annotations on the tool type, with its arguments in a separate `Args` struct. Field doc comments
  of `Args` are the parameter descriptions, the tool type's doc comment is the tool description, and
  `#[tool(name, timeout, requires(..), needs_approval, needs_approval_if = path, on_failure =
  "..{error}..")]` carries the rest; the body is `impl TypedTool` with `&self` (so the tool can hold
  state) taking the parsed `Args` and returning a typed result. The `structured_tool` example uses it.
- The `parameters` schema of every typed tool and `#[function_tool]` no longer carries the Rust type
  `title`, a `description` repeating the tool's, or an unreferenced `$defs`.
- `CapabilityParts::deferred(description)` (X-021): a capability the model loads on demand. Until it
  calls `load_capability`, the prompt carries one catalog line and none of the capability's tools or
  instructions; loading is per agent and run, idempotent, and saved in a paused run's `RunState`
  (`loaded_capabilities`, absent in older states). Guardrails and model settings apply from the start.
- New crate `opai-agents-guardrails` (X-020): `MaxLength`, `PiiRedactor` (redacts by default;
  emails, Luhn-valid cards, SSNs, phone numbers), `PromptInjection` (a heuristic, documented as
  one), `BlockedKeywords` (whole-word, literal) and `SchemaValidator` (a subset of JSON Schema that
  refuses the rest). Each becomes an input or output guardrail with `.input()` / `.output()`; a bad
  configuration is a `BuildError` at construction; a failure never quotes the text. Facade feature
  `guardrails`.
- New crate `opai-agents-tools` (X-019): `calculator` (a parser, not `eval`), `clock` (one
  RFC 3339 shape), `file_read` / `file_list` (one directory, nothing outside it: `..`, symlinks
  that leave and absolute paths refused) and `web_fetch` (`webfetch` feature: private, loopback,
  link-local and reserved addresses refused at connect time, including the `9.`/`11.`/`21.`/`30.`
  blocks, also when written into the URL as a decimal, hex or octal number; cross-origin and
  `https`-to-`http` redirects refused, five hops at most; no system proxy; the 1 MiB response cap
  is applied while reading). Facade features `tools` and `webfetch`.
- Facade features `sessions` (`FileSession`, `FileRunStateStore`) and `observability`
  (`BatchedProcessor`, sinks, `Metrics`), both off by default, and two examples: `file_session` and
  `trace_export`.
- `RedisSession` and `PostgresSession` (`redis` / `postgres` features): the same conversation
  contract in a list or in rows, for a history more than one process shares, with `replace_items`
  atomic in both. Both backends run the shared contract suite, and both ship a `RunStateStore`.
  Values are bound in every statement; a table name is validated before it reaches SQL.
- Every preset has a contract test against a mock server: the protocol it speaks, the reasoning
  field that protocol uses, and a capability it lacks refusing the request instead of sending it.
- **Breaking:** guardrails return a `Verdict`: `Pass`, `Fail { reason, severity }` or
  `Transform(content)` (continue with rewritten content, e.g. redacted data).
  `GuardrailFunctionOutput::tripwire_triggered` is now a method; `pass` / `trip` keep working and
  `fail(reason, severity)` / `transform(content)` are new. A `High` or `Critical` failure cancels
  the guardrails still running in its group. Only a guardrail built with `run_in_parallel(false)`
  may transform the input.
- The run loop shares one `Arc<Agent>` per agent instead of deep-copying the agent on every turn,
  handoff and tool call (about 20% faster on `twenty_tools_ten_turns`).
- **Breaking:** `Agent::resolve_instructions`, `enabled_tools`, `all_function_tools` and
  `enabled_handoffs` take `self: &Arc<Agent>`, and `ToolEnabled::resolve` takes `&Arc<Agent>`.
  Wrap a bare agent with `Arc::new(agent)` to call them.
- **Breaking:** `ModelProvider::get_model` is `async` so a provider can await credentials or a
  lookup. Implement it with `#[async_trait]` (re-exported as `opai_agents::async_trait`) and
  `.await` direct calls.

### Added

- `#[function_tool(timeout = <seconds>)]`.
- `opai_agents_core::utf8_stream::Utf8Stream` for decoding chunked byte streams.
- A `twenty_tools_ten_turns` benchmark.
- `Extensions`: typed per-run values (`RunOptions::with(value)`, `ctx.get::<T>()`,
  `ctx.require::<T>()`).
- `Runtime`: owns the default model provider, the runtime behind blocking calls, the tracing
  switch and processors, and the handoff history markers; `Runtime::global()` keeps the
  process-wide default. `RunOptions::runtime(rt)` runs on a runtime of your own, so two runs on
  two runtimes share no state (X-022). The `set_trace_processors`, `set_tracing_disabled` and
  `set_conversation_history_wrappers` free functions act on `Runtime::global()`. Code that spawns
  its own tasks inside a run should wrap them in `tracing::with_run_tracing_disabled`, which now
  carries the runtime along. Trace processor callbacks no longer run with the processor lock held.
- The `Tool` trait (`FunctionTool::from_tool`), `FunctionTool::typed` for schema-from-struct tools,
  `Tool::requires` / `FunctionTool::require::<T>()` checked before the first turn, and
  `ToolMiddleware` / `ModelMiddleware`.
- A `:<effort>` model-name suffix (`"o4-mini:high"`) for names resolved through a provider.
- `Capability` / `CapabilityParts`: named bundles of tools, instructions, guardrails, default model
  settings and required extensions, mounted with `Agent::capability(..)`.
- `prelude` modules (`opai_agents::prelude`, `opai_agents_core::prelude`) with the types most
  programs need; the facade one also brings `#[function_tool]`.
- `async_trait` is re-exported at the crate root and in the prelude.
- `RunOptions` gains `.tracing(..)`, `.tools(..)` and `.session_opts(..)` so a run can be
  configured without touching nested structs, and `ToolExecutionConfig::new().concurrency(..)`.
- Examples typed their tool arguments with `FunctionTool::typed` instead of hand-written schemas,
  and two new ones join them: `capability` (a named bundle) and `verdict_transform` (redact and
  continue).
- `RunOptions::resolve_with(|call| async { .. })` resolves paused tool calls in-process and
  resumes until the run finishes; `ToolResolution::reject(..)` / `::output(..)` constructors.

### Removed

- Python-name aliases that duplicated the resolution API: `NeedsApproval`, `NeedsApprovalFn`,
  `with_needs_approval`, `with_needs_approval_fn`, `ToolApprovalItem`, `ApprovalDecision`,
  `ApprovalStore`. Use `NeedsResolution`, `with_needs_resolution`, `with_needs_resolution_fn`,
  `ToolInterruptionItem`, `ToolResolution` and `ResolutionStore`. The `needs_approval` macro option
  is still accepted.
- `RunState::approval_status`; use `RunState::resolution_status`.
- **Breaking:** `McpServer::needs_approval_for` is renamed `needs_resolution_for`. Human-approval
  names (`approve` / `reject`, MCP `RequireApproval`, `ToolErrorKind::ApprovalRejected`) stay.

[Unreleased]: https://github.com/charleslyh/openai-agents-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/charleslyh/openai-agents-rs/releases/tag/v0.1.0
