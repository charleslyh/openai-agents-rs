# Compatibility Matrix

## Python module -> Rust crate

The SDK is a Cargo workspace. `opai-agents` (the facade, `crates/facade`) re-exports
`opai_agents_core::*` plus the optional crates, so every path below is reachable from
`opai_agents::…` without naming the crate — except where a row says otherwise.

`RunConfig` rows below use Python's flat field names; in Rust those fields live directly on
`RunOptions` (`options.model_settings`, `options.tracing.workflow_name`, ...) — model selection,
provider, settings and the input filter are their own top-level fields, not a group; `tracing`,
`handoff` and `tools` remain grouped. See the table in
[MIGRATION-FROM-PYTHON.md](./MIGRATION-FROM-PYTHON.md#runconfig-groups).

| Python (`agents.*`) | Rust crate | Where |
| --- | --- | --- |
| `agent`, `agent_output`, `result`, `run`, `run_config`, `run_state`, `run_context` | `opai-agents-core` | `crates/core/src/{agent,agent_output,result,run_context}` 与 `crates/core/src/run/{mod,config}.rs`、`crates/core/src/run_state/` |
| `tool`, `tool_context`, `tool_guardrails`, `function_schema`, `strict_schema` | `opai-agents-core` | `crates/core/src/{tool,tool_guardrails,strict_schema}` |
| `items`, `handoffs`, `guardrail`, `lifecycle`, `usage`, `stream_events` | `opai-agents-core` | `crates/core/src/…` |
| `model_settings`, `models` (the `Model` / `ModelProvider` contracts) | `opai-agents-core` | `crates/core/src/model` (contract only, no HTTP) |
| `context` (trimmers), `memory` (`CompactingSession`) | `opai-agents-core` | `crates/core/src/{context,memory}`; see D13 for why this is not its own crate |
| `tracing` | `opai-agents-core` | `crates/core/src/tracing`; D3 (allowed to depend only on `usage`) |
| `retry` | `opai-agents-core` | `crates/core/src/retry`; `openai_retry_advice` moved to `crates/openai/src/retry_advice.rs` (D7) |
| `models` (OpenAI provider, Responses / Chat Completions) | `opai-agents-openai` | `crates/openai`; facade feature **`openai`** (on by default) |
| `mcp` | `opai-agents-mcp` | `crates/mcp`; the `McpServer` contract stays in core, facade feature **`mcp`** (**off** by default, D6) |
| `extensions` (`sqlite`) / `SqliteSession` | `opai-agents-sessions` | `crates/sessions/src/sqlite.rs`; facade feature `sqlite` |
| — (Rust-only) `FileSession`, `FileRunStateStore` | `opai-agents-sessions` | `crates/sessions`; facade feature `sessions` (**off** by default, X-016 / X-017) |
| — (Rust-only) provider routing and prefixes | `opai-agents-providers` | `crates/providers`; facade feature `providers` |
| — (Rust-only) ready-made tools (web fetch and similar) | `opai-agents-tools` | `crates/tools`; facade features `tools`, `webfetch` |
| — (Rust-only) ready-made guardrails | `opai-agents-guardrails` | `crates/guardrails`; facade feature `guardrails` |
| — (Rust-only) agent teams | `opai-agents-teams` | `crates/teams`; facade feature `teams` |
| — (Rust-only) batched trace export, sinks, metrics | `opai-agents-observability` | `crates/observability`; facade feature `observability` (**off** by default, X-018) |
| `testing` | `opai-agents-testing` | `crates/testing`; re-exported as `opai_agents::testing` (D2) |
| `decorators` (`@function_tool`) | `opai-agents-macros` | `crates/macros`; `#[function_tool]` |
| `realtime`, `voice`, `prompts`, `computer`, `editor`, `repl` | — | Not ported |


Standard reference: `vendor/openai-agents-python` @ **v0.23.1** (`openai-agents==0.23.1`).
Re-sync the vendored tree with `bash scripts/sync_vendor.sh`.

Scope: provider-neutral. The SDK targets any OpenAI Responses / Chat Completions compatible endpoint, so OpenAI-hosted features are not planned (see [DEVIATIONS.md#scope](./DEVIATIONS.md#scope)); they appear below as **X**.

Legend: **X** = out of scope (OpenAI-hosted) · **S** = supported · **P** = partial · **N** = not supported · **D** = intentional deviation (see [DEVIATIONS.md](./DEVIATIONS.md))

## Core

| Capability | Status | Notes |
|------------|--------|-------|
| `Agent` (name, instructions, tools, model, model_settings, tool_use_behavior, reset_tool_choice) | S | `instructions` may be static or a dynamic closure of `(context, agent)` |
| `Agent.model` as a name + provider resolution (`str \| Model`) | S | One field of `Option<ModelRef>` covers both cases, like Python's union; names resolve via `RunConfig.model_provider` (D-013, X-032) |
| `Agent.output_type` / `AgentOutputSchema` | S | `schemars` + `ensure_strict_json_schema`; non-object types wrapped under `response` |
| `Agent.clone` | N | Use `Clone` on the struct (Rust idiom) |
| `Runner::run` / `run_blocking` / `run_state` | S | D-001 naming for the sync entry |
| `RunResultStreaming.cancel(mode)` | S | `CancelMode::Immediate` / `AfterTurn` (D-031) |
| `RunOptions.max_turns = None` (unbounded run) | S | `None` disables the limit; `RunOptions::default()` keeps `Some(10)` (D-042) |
| `Agent.as_tool` keywords beyond `name` / `description` / `needs_approval` (`needs_resolution`) / `max_turns` | N | No `run_config` / `hooks` / `session` / `custom_output_extractor` / `on_stream` / structured `parameters` (D-043) |
| Tool output parts (`ToolOutputText` / `ToolOutputImage` / `ToolOutputFileContent`) | N | A tool result is one JSON value rendered as text (D-044) |
| Multimodal user input (images, audio, files) | S | `ItemHelpers::user_message` + `ContentPart` build the Responses-format parts the model sees (X-031); the input side only, not tool output |
| `RunOptions.auto_previous_response_id` | N | No server conversation tracker (D-045) |
| `error_handlers={"max_turns": ...}` | S | `RunOptions.error_handlers` (D-033); other kinds N |
| `Runner::run_streamed` / `RunResultStreaming` | S | Item + agent events plus raw Responses wire events on both OpenAI APIs (D-011) |
| `FunctionTool` | S | Manual schema or `#[function_tool]` |
| `@function_tool` / proc-macro | S | Full `schemars` schema; `Vec<T>`, nested structs, enums and `Option<T>` supported |
| Tool context injection | S | Optional first `ToolContext` / `RunContextWrapper` parameter |
| Parallel function tools | S | `join_all`; results ordered by model tool-call order |
| `ToolExecutionConfig.max_function_tool_concurrency` | S | `options.tool_options.max_concurrency` (the one-field `ToolExecutionConfig` was folded in, X-042); slots free on completion, results keep call order (D-029) |
| `FunctionTool` `timeout_seconds` / `timeout_behavior` / `timeout_error_function` | S | `ToolTimeoutError` for `RaiseException`; parity-tested message (D-029) |
| `failure_error_function` | P | Sync formatter or `raise_on_error`; default message sent to the model (B7) |
| `tool_use_behavior` callable | P | Sync `ToolUseBehavior::Custom` |
| `RunConfig.tool_not_found_behavior` | S | B10 |
| `RunConfig.tool_name_collision_policy` | S | D-032 |
| `RunConfig.reasoning_item_id_policy` | S | Checked against Python (D-035) |
| `run_error_handlers` (`max_turns`, `model_refusal`, `invalid_final_output`), `ModelRefusalError` | S | D-033 |
| `RunConfig.output_guardrail_blocked_message` | S | Tool-derived final outputs only; checked against Python (D-036) |
| `RunConfig.tool_error_formatter` | S | Rejection and not-found messages (D-009) |
| `RunConfig.call_model_input_filter` | S | D-M |

## Model layer

| Capability | Status | Notes |
|------------|--------|-------|
| `Model` trait (`get_response` / `stream_response`) | S | `stream_response` emits Responses wire events (D-011) |
| OpenAI Responses API model | S | via `async-openai` config + raw HTTP; real SSE, events forwarded verbatim (D-011) |
| OpenAI Chat Completions model | S | real SSE; chunks are synthesized into Responses wire events (D-011); converters checked against Python, tolerant of non-conforming servers (D-040) |
| Third-party servers (base URL + key) | S | `stream_options` opt-in, DeepSeek reasoning replay, generated tool call ids, `finish_reason` handling (D-040) |
| Default API = Responses | S | `set_default_openai_api` |
| `ModelProvider` / `MultiProvider` | S | `prefix/model` routing, default prefix `openai`; `get_model` is async (X-008) |
| `OpenAIProvider` | S | Reads `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` (the key is optional with a base URL); caches per name; API per provider, global or by host (D-I) |
| `CompatibleProvider` | S | Provider-neutral entry: base URL, optional key, Chat Completions by default (D-013) |
| Model retry (`ModelSettings.retry`, `retry_policies`) | S | Checked against Python scenario by scenario; typed `ModelError::Status` / `Connection` (D-034) |
| Per-attempt `ModelSettings.timeout` | S | `ModelError::Timeout`; retryable (D-034) |
| Litellm / other providers | N | Register a custom `ModelProvider`; the `opai-agents-providers` crate ships presets (DeepSeek, Gemini, Groq, OpenRouter, Anthropic, Ollama) and a capability matrix (X-013) |

## Streaming wire events

`StreamEvent::RawResponse.data` is one Responses API wire event on every backend
(see [DEVIATIONS.md D-011](./DEVIATIONS.md#streaming-wire-contract)). **F** = forwarded verbatim
from the provider, **S** = synthesized by the adapter, **N** = not emitted.

| Event | Responses | Chat Completions | `ScriptedModel` |
|-------|-----------|------------------|-----------------|
| `response.created` | F | S | S |
| `response.output_item.added` / `.done` | F | S | S |
| `response.content_part.added` / `.done` | F | S | S |
| `response.output_text.delta` | F | S | S |
| `response.output_text.done` | F | N (Python's chat handler does not emit it) | S |
| `response.reasoning_summary_part.added` / `.done` | F | S (from `reasoning_content`) | S |
| `response.reasoning_summary_text.delta` / `.done` | F | S (from `reasoning_content`) | S |
| `response.reasoning_text.delta` / `.done` | F | S (from `reasoning`) | S |
| `response.function_call_arguments.delta` | F | S | S |
| `response.function_call_arguments.done` | F | N | S |
| `response.completed` | F | S | S |
| `response.refusal.delta` / `.done` | F | S (from `delta.refusal`) | N |
| `response.output_text.annotation.added` | F | N | N |
| MCP / hosted-tool events | F | N | N (hosted tools not planned, D-006) |
| `sequence_number` | forwarded as-is | synthesized, 0-based | synthesized, 0-based |
| `logprobs` payloads | forwarded as-is | `[]` | `[]` |
| `usage` token details | forwarded as-is | cached / reasoning tokens (D-016) | totals only |

No emitter synthesizes `response.in_progress` / `response.queued`; the Responses adapter forwards
them like any other provider event, and it reads the response id out of them when the terminal
`response.completed` never arrives.

## Model settings

`ModelSettings` covers 22 fields: `temperature`, `top_p`, `frequency_penalty`,
`presence_penalty`, `tool_choice` (typed enum), `parallel_tool_calls`, `truncation`, `max_tokens`,
`reasoning`, `verbosity`, `metadata`, `store`, `top_logprobs`, `include_usage`,
`response_include`, `extra_body`, `extra_headers`, `extra_query`, `preserve_raw_usage`,
`extra_args`, `timeout`, `retry`. `opai_agents::model_settings::merge(base, over)` overlays
non-`None` values and merges dictionaries, matching Python's effect (`ModelSettings.resolve`); it is
a free function here rather than a method, so the merge rule lives with the layer that holds both
values. `retry` and `reasoning` are merged field by field (D-034, X-036).

`reasoning` is a typed `Reasoning { effort, summary, extra }` (Python: `openai.types.shared.Reasoning`;
unknown effort/summary strings and untyped fields such as `mode` round-trip). Responses sends it as
the `reasoning` object; Chat Completions sends `effort` as `reasoning_effort` and warns about the
untyped fields, like Python. A `:<effort>` suffix on a model name resolved through a provider
(`"o4-mini:high"`) is Rust-only (X-006).

Not ported: `prompt_cache_retention`, `context_management`, `prompt_cache_options` — three
OpenAI-hosted server features (D-017); reach them with `extra_body` / `extra_args` when a server
does support them.

Request-body precedence, highest first (matching Python):

1. `extra_body` — Python hands it to the OpenAI SDK as a nested argument that is merged over the
   body, so it overrides both mapped settings and `extra_args`.
2. mapped settings — `temperature`, `max_output_tokens`, `metadata`, `include`, …
3. `extra_args` — fills only keys nothing else set; a key that collides with a mapped setting or
   a request field such as `model` is an error (D-024), not a silent drop. Python additionally
   requires these keys to be *typed* SDK parameters; arbitrary fields belong in `extra_body`
   (D-025).

The overlay (Python: `ModelSettings.resolve`) replaces every mapping when the override sets it,
except `extra_args`, whose dictionaries are merged (`model_settings.py:273`).

## Run items

| Item | Status |
|------|--------|
| `MessageOutputItem`, `ToolCallItem`, `ToolCallOutputItem`, `ToolApprovalItem` (named `ToolInterruptionItem`, D-048) | S |
| `HandoffCallItem`, `HandoffOutputItem` | S |
| `ReasoningItem` | S |
| `CompactionItem` | N |
| Hosted-MCP / tool-search items | X |

## Handoffs

| Capability | Status | Notes |
|------------|--------|-------|
| Basic handoff (tool + agent switch) | S | Sibling tools run first; extra handoffs ignored with Python's message (B8) |
| `HandoffCallItem` / `HandoffOutputItem` | S | |
| `handoff_span` | S | |
| `input_filter` / `RunConfig.handoff_input_filter` | S | D-003 |
| `nest_handoff_history`, `handoff_history_mapper` | S | Opt-in, parity-tested against Python (D-003) |
| `on_handoff` callback / `input_type` | P | Schema supplied explicitly, arguments parsed but not schema-validated (D-003) |

## HITL

| Capability | Status | Notes |
|------------|--------|-------|
| `needs_approval` (fixed or dynamic) | S | Named `needs_resolution`; the Python names are aliases (D-048) |
| `interruptions`, `RunState` approve/reject | S | Plus `RunState::provide_output`, which Python lacks (D-048) |
| Sticky `always_approve` / `always_reject` | S | |
| `to_json` / `from_json` | S | Schema `openai-agents-rs/4` (D-012); `openai-agents-rs/3`, `openai-agents-rs/2`, `openai-agents-rust/1` and `openai-agents-rust/2` payloads still load |
| `Agent.as_tool` nested approvals | S | Bubbles to the outer `RunState` |
| `Agent.as_tool` config beyond `needs_approval` / `max_turns` | N | No `run_config`, `hooks`, `session`, `failure_error_function`, `is_enabled`, `parameters` / `input_builder` (D-043) |
| Custom output extractor / `on_stream` | N | D-043 |

## MCP

| Capability | Status | Notes |
|------------|--------|-------|
| `MCPServerStdio` | S | `McpClient::stdio`; restricted environment, child killed on drop (D-041) |
| `MCPServerStreamableHttp` | S | `McpClient::streamable_http`; SSE and JSON replies, session id (D-041) |
| MCP protocol 2026-07-28 (stateless) | S | Rust-only ahead of Python. `server/discover` first, per-request `_meta` (version, capabilities, client info), `Mcp-Method` / `Mcp-Name` headers, `ttlMs` honoured for the tool list; falls back to the `initialize` handshake for older servers (X-026) |
| MCP 2026-07-28: multi round-trip requests (`input_required`), `subscriptions/listen`, tasks extension, `x-mcp-header` | N | `input_required` is reported as an error; the client declares no capability that could answer it |
| `MCPServerSse` (legacy SSE transport) | N | Superseded by streamable HTTP |
| `Agent.mcp_servers`, `Agent.mcp_config.convert_schemas_to_strict` | S | Tools listed every turn; the Rust field is `Agent.mcp_settings` |
| `tool_filter` (static, dynamic), `cache_tools_list`, `require_approval`, `use_structured_content` | S | |
| `include_server_in_tool_names`, `tool_meta_resolver`, retries, prompts, resources, `mcp_tools_span` | N | D-041 |
| `HostedMCPTool` | X | OpenAI-hosted |

## Sessions

| Capability | Status | Notes |
|------------|--------|-------|
| `Session` trait, `InMemorySession` | S | `RunOptions.session` (D-027) |
| `RunConfig.session_input_callback`, `SessionSettings.limit` | S | `options.session_input_callback`, `options.session_settings`; checked against Python (D-027) |
| `SqliteSession` (feature `sqlite`) | S | Python-compatible schema; files interchangeable (D-038) |
| `FileSession` (feature `sessions`) | S | Rust-only: JSONL, locked across processes; passes the shared `Session` contract (X-017) |
| `RedisSession` (feature `redis`) | S | Rust-only: a list, `replace_items` in one MULTI, optional TTL; same contract (X-017) |
| `PostgresSession` (feature `postgres`) | S | Rust-only: rows, values bound, table name validated; same contract (X-017) |
| Shared `Session` contract (`core::session_contract`, core feature `session-contract`) | S | Rust-only: the suite every backend runs (X-017) |
| `RunStateStore`: file, Redis, Postgres | S | Rust-only: a run that paused for an approval, stored and reloaded (X-016) |
| OpenAI-conversations session, `responses.compact` compaction | X | OpenAI-hosted |
| `ToolOutputTrimmer` | P | Checked against Python; string outputs only (D-039) |
| `ContextWindowTrimmer`, `chain_input_filters` | S | New, provider-neutral (D-039) |
| `CompactingSession`, `Summarizer`, `ModelSummarizer`, `Session::replace_items` | S | New, replaces the OpenAI-only compaction (D-039) |

## Context, guardrails, hooks

| Capability | Status | Notes |
|------------|--------|-------|
| `RunContextWrapper` (type-erased) | S | `context::<T>()` / `try_context::<T>()`; D-014 |
| `RunOptions.context` | S | |
| Input / output guardrails | S | `run_in_parallel` honoured; parallel tripwire cancels the model call (B9); verdicts add a reason, a severity and `Transform` (X-012) |
| Guardrail results on `RunResult` | S | |
| `RunHooks` / `AgentHooks` | S | All methods default to no-op |
| Tool input/output guardrails | S | Parity-checked; not persisted in `RunState` (D-029) |
| Dynamic `is_enabled` (tools, handoffs) / `needs_approval` closures | S | `ToolEnabled::dynamic`; `NeedsResolution::Dynamic` |

## Tracing

| Capability | Status | Notes |
|------------|--------|-------|
| `trace`, `agent_span`, `function_span`, `generation_span`, `custom_span` | S | |
| `handoff_span`, `response_span`, `guardrail_span` | S | |
| Per-run `tracing_disabled` | S | Takes precedence over the global switch |
| `trace_id` / `group_id` / `trace_metadata` injection | S | |
| `trace_include_sensitive_data` | S | Maps to `ModelTracing::EnabledWithoutData` |
| Processor start events | S | `InMemoryProcessor::started_spans` / `started_traces` |
| `flush_traces` | S | Calls `TracingProcessor::force_flush` |
| `task_span` / `turn_span`, `RunConfig.tracing` | S | Span tree checked against Python (D-037); no `api_key` (cloud export is out of scope) |
| `Span.started_at` / `ended_at` / `SpanError` | S | Set on drop; a failing tool and an exhausted turn budget record an error |
| speech / transcription spans | N | |
| OpenAI cloud export | N | D-004, not planned |
| `SpanData` payloads (`input` / `output` / `tools`) | N | Only names and usage are recorded |
| `BatchedProcessor`, `ConsoleSink`, `JsonlSink`, `Metrics` (feature `observability`) | S | Rust-only: batched export that never blocks the run, and counters over the same stream (X-018) |
| `OtelSink` (feature `otel`) | S | Rust-only: spans into whatever OpenTelemetry pipeline the application installed — OTLP included — through the API only, so no exporter is pulled in (X-018) |
| `TracingSink` (feature `observability`) | S | Rust-only: SDK events as `tracing` events under the target `opai_agents`, so the application's own subscriber and `RUST_LOG` see a run (X-018) |
| `calculator`, `clock`, `file_read`, `file_list` (feature `tools`) | S | Rust-only: local tools with their limits built in — a parser instead of `eval`, one RFC 3339 shape, one directory and nothing outside it (X-019) |
| `web_fetch` (feature `webfetch`) | S | Rust-only: private, loopback, link-local and reserved addresses refused at connect time and on every redirect hop; no proxy; 1 MiB streamed cap (X-019) |
| `MaxLength`, `PiiRedactor`, `PromptInjection`, `BlockedKeywords`, `SchemaValidator` (feature `guardrails`) | S | Rust-only: input and output guardrails that pass, fail or rewrite; a bad configuration fails at construction (X-020) |

## Testing

The `testing` module mirrors `agents.testing`; HTTP-level assertions live in the crate's own
tests, which drive `wiremock` directly rather than through a shipped mock layer.

| Capability | Status | Notes |
|------------|--------|-------|
| `ScriptedModel` (`new`, `enqueue`, `extend`, `calls`, `assert_complete`) | S | |
| `ModelStep` (`output`, `raise_error`, `raise_model_error`, `with_retry_advice`) | S | `responder` / `stream_events` not ported (D-020) |
| `ModelCall` (incl. `streamed`, `output_schema_name`) | S | `output_schema` / `handoffs` / `prompt` recorded only by name, if at all |
| `remaining_steps`, `first_call`, `last_call` | S | |
| `set_default_usage` | S | |
| `ModelScriptError`, `InvalidModelStep`, `UnexpectedModelCall`, `UnconsumedModelSteps` | S | |
| `assistant_message`, `function_call` | S | |
| `ScriptedModel` streaming | S | Replays a step as standard Responses wire events (D-011) |
| `ModelStepSpec` (dict form) | N | Rust steps are typed; no dict form |
| `ScriptedSandboxSession` | N | |

## Verification layers

0. `cargo fmt --all -- --check`, `cargo clippy --all-features --all-targets -- -D warnings`,
   `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --all-features`, `scripts/sync_vendor.sh --check`
1. `cargo test --no-default-features` — ScriptedModel behavior
2. `cargo test --all-features` — OpenAI HTTP contracts via wiremock, SQLite sessions
2.5 `cargo test --test property_core` — invariants over generated inputs (proptest);
   `cargo test --test openai_wiremock` — whole request bodies (insta snapshots)
3. `.venv/bin/python conformance/run_parity.py --check` then `cargo test --test parity_scenarios`;
   `cargo test --features mcp --test mcp_interop` and `--test chat_convert_parity` need the venv
4. `.github/workflows/nightly.yml` — the examples against a live endpoint, both APIs
5. `cargo bench` — per-turn latency
6. `.github/workflows/coverage.yml` — line coverage ratchet
