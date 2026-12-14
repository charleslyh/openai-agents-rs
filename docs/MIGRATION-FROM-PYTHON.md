# Migrating from openai-agents-python

For someone who knows the Python SDK (@ `v0.23.1`) and wants the same thing in Rust. It lists
what maps directly, what changes shape, and — the part that actually costs time — **what you have
to write yourself**.

The full support matrix is [COMPAT.md](./COMPAT.md); the reasoning behind each difference is
[DEVIATIONS.md](./DEVIATIONS.md).

## 1. What maps almost one-to-one

| Python | Rust |
|--------|------|
| `Agent(name=..., instructions=..., tools=..., handoffs=..., model=..., model_settings=..., output_type=..., hooks=...)` | `Agent::new(name).instructions(..).tools(..).handoffs(..).model(..).model_settings(..).output_type(..).hooks(..)` |
| `Runner.run(agent, input)` | `Runner::run(&agent, input, RunOptions::default()).await` |
| `Runner.run_sync(...)` | `Runner::run_blocking(&agent, input, RunOptions::default())` (D-001) |
| `tool_use_behavior={"stop_at_tool_names": ["x"]}` | `tool_use_behavior(ToolUseBehavior::StopAtTools { names: vec!["x".into()] })` (X-028); `"run_llm_again"` / `"stop_on_first_tool"` are `RunLlmAgain` / `StopOnFirstTool` |
| `Runner.run_streamed(...)` + `async for` | `Runner::run_streamed(agent, input, opts)` + `next_event().await` |
| `streamed.final_output`, `.context_wrapper.usage`, `.last_agent`, `.interruptions` read after the stream | the last event of a streamed run, `StreamEvent::RunCompleted(Box<Result<RunResult, RunFailure>>)`: `Ok(result)` with `result.status()` (`Completed`/`Interrupted`/`Cancelled`), `result.final_output`, `result.output_origin()`, `result.rewritten_by()`, `result.usage`, `result.last_agent_name`; `Err(failure)` (`failure.kind`, `.message`, `.usage`, `.turns`, `.last_agent_name`) when the run produced no `RunResult` at all (X-027) |
| `@function_tool` | `#[function_tool]` (schema from Rust types, doc comment = description; D-002) |
| `handoff(agent)` / `handoff(agent, tool_name_override=...)` | `handoff(agent)` / `handoff_with(agent, name, description)` |
| `input_guardrails` / `output_guardrails` | `input_guardrail(name, fn)` / `output_guardrail(name, fn)`, returning a `GuardrailFunctionOutput` (`Verdict`: pass, fail, transform) |
| `RunHooks` / `AgentHooks` subclasses | `impl RunHooks` / `impl AgentHooks` (every method has a no-op default) |
| `SQLiteSession` | `SqliteSession` (feature `sqlite`; **the same database file works in both SDKs**, D-038) |
| `RunConfig(...)` / `RunOptions(...)` | `RunOptions::default()` plus fields or chain methods, see [RunConfig groups](#runconfig-groups). `RunOptions` is `#[non_exhaustive]`, so a struct literal does not compile outside the crate |
| `ModelSettings(...)` | `ModelSettings { .. }` (22 fields; 3 OpenAI-only ones are not ported, D-017) |
| `settings.resolve(override)` | `model_settings::merge(&settings, override)` — a free function named `merge`, not a method (X-037) |
| `Runner.run(agent, state)` after HITL | `Runner::run_state(&agent, state, opts)` |
| `ScriptedModel` / `ModelStep` | `ScriptedModel` / `ModelStep` in `opai_agents::testing` |

## 2. Differences you will hit on day one

| Python | Rust | Why |
|--------|------|-----|
| `RunContextWrapper[TContext]`, generic over the context | `RunContextWrapper` carrying `Arc<dyn Any>`; `context::<T>()` / `try_context::<T>()` | No generic parameter threaded through `Agent` / `Runner` (D-014). Type errors surface at runtime with an explicit message |
| `Agent` is mutable, `agent.tools.append(t)` | `Agent` is a plain cloneable value; `Agent::new(..).tools(vec![..])` | Owned graph (D-030) |
| Cyclic handoffs: build, then mutate `handoffs` | `handoff_to_name("A")` — a late-bound handoff resolved by name at run time | Rust cannot build a cyclic owned graph (D-030) |
| `max_turns=10` default; `None` disables | same: `RunOptions::default()` is `Some(10)`, `None` disables the limit | D-042 |
| Exceptions (`MaxTurnsExceeded`, `ModelBehaviorError`, …) | `AgentsError` enum (`AgentsError::MaxTurns(..)`, `AgentsError::Model(ModelError::Behavior(..))`) | Rust has no exception hierarchy |
| `failure_error_function=None` raises | `FunctionTool::raise_on_error()` | B7 |
| Default API is Responses | Default is **Chat Completions**; opt into Responses with `set_default_openai_api(Responses)` or the `openai_responses/<model>` prefix | D-I: nearly every compatible server speaks Chat Completions |
| `AsyncOpenAI` client passed around | `OpenAIProvider::from_env()` / `CompatibleProvider::new(base_url)`; `MultiProvider` for `prefix/model` routing | D-013 |
| Tool returns `str` or a structured output part | Tool returns one `serde_json::Value`, rendered as text | D-044: images / files cannot be handed back to the model |
| `Agent.as_tool(...)` with ~18 keywords | `AsToolConfig { name, description, needs_resolution, max_turns, on_stream, inherit_context, context }` | D-043 |
| `enable_verbose_stdout_logging()` | the `tracing` crate | — |

## 3. What you must write yourself

This is the real cost of migrating, and it is why the README's positioning section exists.

| You want | Python gives you | In Rust you write |
|----------|------------------|-------------------|
| Web search, file search, code interpreter, image generation | `WebSearchTool`, `FileSearchTool`, `CodeInterpreterTool`, `ImageGenerationTool` | A `FunctionTool` (or an MCP server) that calls the API you want |
| Remote MCP through OpenAI | `HostedMCPTool` | `McpClient::streamable_http(..)` — your SDK talks to the server instead of OpenAI |
| Shell commands | `ShellTool` / `LocalShellTool` | A `FunctionTool` that runs `tokio::process::Command`. **Do your own sandboxing** |
| File edits | `ApplyPatchTool` + `apply_diff` | A `FunctionTool` over your own patch application |
| Computer use | `ComputerTool` + `Computer` | A `FunctionTool` driving your own automation |
| Trace export to a backend | `add_trace_processor(BatchTraceProcessor(...))`, `set_tracing_export_api_key` | `impl TracingProcessor` for OTLP / Langfuse / whatever you use. Cloud export is not planned (D-004) |
| Long-context handling via the API | `OpenAIResponsesCompactionSession` (`responses.compact`) | `CompactingSession` + `ModelSummarizer` (any model), or `ContextWindowTrimmer` / `ToolOutputTrimmer` as a `call_model_input_filter`. All of them are `ContextReducer`s that compose with `ChainReducer`. Provider-neutral, and not OpenAI-only (D-039) |
| Redis / MongoDB / SQLAlchemy session storage | `agents.extensions.memory.*` | `impl Session` |
| Realtime / voice | `agents.realtime`, `agents.voice` | Not available |
| A sandboxed execution runtime | `agents.sandbox` | Not available; isolate at the process/container level |

## 4. Things that are better here

Not a migration aid, but worth knowing before you decide it is a downgrade:

- `run_blocking` / `run_blocking_on` work from any thread, with or without a runtime (D-001).
- `CancelMode::{Immediate, AfterTurn}` and `cancel_on_drop(true)` — Python's `cancel()` has no
  "let the turn finish" mode (D-031).
- `CompatibleProvider`: a base URL with an optional key, for vLLM / Ollama / LiteLLM / gateways.
- The Chat Completions adapter tolerates non-conforming servers (missing tool-call ids, list
  `content`, error chunks) and replays DeepSeek reasoning / Gemini thought signatures /
  Claude thinking blocks (D-040).
- `ensure_strict_json_schema` has depth and node budgets, so a hostile or pathological schema
  cannot blow up the process.
- The stdio MCP client clears the child's environment down to a safe allow-list instead of
  inheriting your API keys (D-041).
- A resolution given through `RunState` is bound to the agent, tool and arguments of the call it
  answered: an approval cannot be carried to a call whose arguments changed, even in a stored
  state (X-010). Resuming also checks a fingerprint of the agent graph (X-011).
- A guardrail returns a `Verdict`: pass, fail (with a reason and a severity) or
  `Transform(content)`, so it can redact and let the run continue instead of only stopping it
  (X-012).
- `FunctionTool::typed`: one `#[derive(Deserialize, JsonSchema)]` struct gives you the tool's
  schema and its parsed arguments, so a tool needs no hand-written JSON.
- `Capability`: a named bundle of tools, instructions, guardrails and model settings you mount on
  an agent, equal to handing over its parts by hand (X-007).
- `ModelProvider::get_model` is `async`, so a provider can fetch credentials or look a deployment
  up before it builds the model (X-008).

## RunConfig groups

Python's `RunConfig` is one flat dataclass passed as a keyword argument to `Runner.run`. Rust has no
keyword arguments, so its fields live directly on `RunOptions` -- there is no separate `RunConfig`
type to reach through. Model selection (`model_ref`), the provider that resolves a name
(`model_provider`), the settings overlay (`model_settings`), the per-call input filter
(`model_input_filter`), the session input callback (`session_input_callback`) and the session read
settings (`session_settings`) are each their own field on `RunOptions`, not a group -- grouping them
invited `*group = SomeType::new().edit(..)` to silently drop whatever an earlier chain call had set
on a different field of the same group (X-038), and the edit closures of the groups that were tried
(`.model_opts(..)`, `.session_policy(..)`) had no real callers (X-040). The remaining topics
(`tracing`, `handoff`, `tools`) are genuine clusters and stay grouped: each is its own
plain struct (all fields public). Replace a whole group with its chain method
(`.tracing(TracingOptions { .. })`, `.handoff(..)`, `.tools(..)`) or assign fields directly
(`options.tracing.workflow_name = Some(..)`). `RunOptions` also chains the common ones directly
(`model`, `provider`, `model_settings`, `model_input_filter`, `session_input_callback`,
`session_settings`, `max_turns`, `session`, `hooks`, `insert_context`).

| Python `RunConfig` field | Rust |
| --- | --- |
| `model` | `options.model_ref` (chain: `.model(..)`) |
| `model_provider` | `options.model_provider` (chain: `.model_provider(..)`) |
| `model_settings` | `options.model_settings` (chain: `.model_settings(..)` replaces; set individual fields via `ModelSettings { field: Some(..), ..Default::default() }`) |
| `reasoning_item_id_policy` | `options.keep_reasoning_id: bool` (default `true`; assign the field directly, there is no chain method) -- a plain bool, not an enum: it governs history encoding (does a reasoning item keep its id when a run's items become the next model input), independent of model selection or session use, and there is no third state |
| `call_model_input_filter` | `options.model_input_filter` (chain: `.model_input_filter(..)`, which takes an already-built `CallModelInputFilter` -- build one with `context::input_filter(..)` or `reducer_filter(..)`, mirroring `HandoffOptions::input_filter`) -- named with the `model_` prefix to tell it apart from `HandoffOptions.input_filter`, a one-shot rewrite at handoff time, not a per-call one |
| `tracing_disabled` | `options.tracing.disabled: Option<bool>` -- `None` (the default) inherits the `Runtime`'s own switch, `Some(_)` overrides it for this run |
| `workflow_name`, `trace_id`, `group_id` | `options.tracing.workflow_name`, `.trace_id`, `.group_id` |
| `trace_metadata` | `options.tracing.metadata` |
| `trace_include_sensitive_data` | `options.tracing.include_sensitive_data` |
| `tracing` | `options.tracing.include_task_and_turn_spans` |
| `session_input_callback`, `session_settings` | `options.session_input_callback`, `options.session_settings` (not `options.session`, which is the session object itself). Both are plain fields, assigned directly. Both only take effect when `options.session` is set |
| `nest_handoff_history`, `handoff_history_mapper`, `handoff_input_filter` | `options.handoff.nest_history`, `.history_mapper`, `.input_filter` |
| `tool_not_found_behavior`, `tool_execution`, `tool_name_collision_policy` | `options.tool_options.not_found_behavior`, `.max_concurrency` (Python's `tool_execution` has one field; the wrapper is gone, X-042), `.name_collision_policy` |
| `tool_error_formatter`, `output_guardrail_blocked_message` | `options.tool_options.error_formatter`, `.guardrail_blocked_message` |
| `input_guardrails`, `output_guardrails` | `options.input_guardrails`, `options.output_guardrails` |
| `context=` | `options.insert_context(value)` -- inserts into `options.extensions`, one typed value each (it also absorbed the former `context(..)`, which was a forward to the same insert) |

```rust
let mut options = RunOptions::new()
    .insert_context(tenant)
    .model_settings(opai_agents::ModelSettings { temperature: Some(0.2), ..Default::default() })
    .tools(|t| *t = t.clone().not_found_behavior(ToolNotFoundBehavior::ReturnErrorToModel));
// Fields whose setter was removed are plain assignments.
options.max_turns = Some(6);
options.keep_reasoning_id = false;
```
