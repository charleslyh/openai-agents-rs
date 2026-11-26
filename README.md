# OpenAI Agents SDK (Rust)

Rust port of the [OpenAI Agents Python SDK](https://github.com/openai/openai-agents-python) **v0.23.1**.

Supported now: **Agent**, **Runner** (`run` / `run_blocking` / `run_streamed`), **FunctionTool** (+ `#[function_tool]` with full `schemars` schemas), **handoffs** (`HandoffCallItem` / `HandoffOutputItem` + `handoff_span`), **structured output** (`output_type`), **run context**, **input/output guardrails**, **lifecycle hooks**, **ModelProvider** name resolution, **extended `ModelSettings`**, **local Tracing**, **Responses + Chat Completions**.

## Positioning

This is a **provider-neutral** agent SDK, not a client for the official OpenAI service. It runs
the Python SDK's agent loop (tools, handoffs, guardrails, sessions, tracing, HITL) on top of **any
endpoint that speaks the OpenAI Responses or Chat Completions protocol**: OpenAI itself, but also
gateways, self-hosted servers and third-party models. Point it at a different provider with a base
URL and key.

Consequently, features that exist only because OpenAI hosts them are **out of scope**: hosted tools
(web / file search, code interpreter, image generation, hosted MCP, computer, shell, apply_patch),
server-side prompts (`Agent.prompt`), the Conversations API and `responses.compact`, and OpenAI
trace export. Anything that only needs a compatible *protocol* is in scope. See
[`docs/DEVIATIONS.md`](./docs/DEVIATIONS.md#scope) for the full list.

## Crates and features

Depend on `opai-agents`; it re-exports everything below under the paths the SDK has always had.

| Crate | What it holds | Pulled in by |
| --- | --- | --- |
| `opai-agents-core` | agents, tools, handoffs, guardrails, the run loop, sessions, tracing, and the `Model` / `ModelProvider` / `McpServer` contracts. No HTTP client, database or process spawning | always |
| `opai-agents-macros` | `#[function_tool]` | always |
| `opai-agents-testing` | `ScriptedModel` and item builders (`opai_agents::testing`) | always |
| `opai-agents-openai` | Chat Completions and Responses adapters, `OpenAIProvider`, `CompatibleProvider` | feature `openai` (**default**) |
| `opai-agents-mcp` | MCP client: stdio and streamable HTTP, tool filters, `McpServerManager` | feature `mcp` |
| `opai-agents-providers` | provider presets (DeepSeek, Gemini, Groq, OpenRouter, Anthropic, Ollama), the capability matrix and the offline model | feature `providers` |
| `opai-agents-sessions` | `FileSession` / `FileRunStateStore`; `SqliteSession` (file-compatible with the Python SDK); Redis and Postgres variants | features `sessions`, `sqlite`, `redis`, `postgres` |
| `opai-agents-observability` | console, JSONL and OpenTelemetry export, metrics | features `observability`, `otel` |
| `opai-agents-tools` | calculator, clock, read-only files, `web_fetch` with private networks refused | features `tools`, `webfetch` |
| `opai-agents-guardrails` | length, personal data, prompt injection, keywords, JSON Schema | feature `guardrails` |
| `opai-agents-teams` | agent teams: a lead and long-lived teammates with mailboxes, a shared task list and a budget (experimental) | feature `teams` |

```toml
opai-agents = "0.3"                                                        # core + OpenAI
opai-agents = { version = "0.3", features = ["providers", "tools", "guardrails"] }
opai-agents = { version = "0.3", features = ["mcp", "sqlite"] }            # plus MCP and SQLite
opai-agents = { version = "0.3", default-features = false }                # core only, bring your own Model
```

Features add up; `providers` is what makes `zero_config_options` work with anything but OpenAI.

Contributors: each crate carries an `AGENTS.md` with its boundary rules and the traps worth
knowing before you change it (`crates/core/AGENTS.md`, `crates/mcp/AGENTS.md`, and so on).

With `default-features = false` the build contains no HTTP client. A model *name* then needs a
provider you set yourself (`RunConfig.model.provider`, or `set_default_model_provider_factory`).
With `openai`, `Runner` installs the OpenAI provider on its first call, so `OPENAI_API_KEY`
(or `OPENAI_BASE_URL`) is enough. See D-047 in [`docs/DEVIATIONS.md`](./docs/DEVIATIONS.md).

## Quick start

```rust
use opai_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<(), AgentsError> {
    let agent = Agent::new("Assistant")
        .instructions("You only respond in haikus.")
        .model_name(std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4.1-mini".into()));
    let result = Runner::run(&agent, "Tell me about recursion.", RunOptions::new()).await?;
    println!("{}", result.final_output);
    Ok(())
}
```

`opai_agents::prelude` holds the types most programs need; everything else is at the crate root.

### Start a project

```bash
cargo install --git https://github.com/charleslyh/openai-agents-rs opai-agents-scaffold   # installs `cargo-opai`
cargo opai new my-agent              # templates: chat (default), tools, hitl
cd my-agent && AGENTS_OFFLINE=1 cargo run   # no key needed; set one to talk to a model
```

The generated project depends on `opai-agents` with `providers`, so a key in the environment (or
`AGENTS_OFFLINE=1`) is the whole setup. `--path` points it at a local checkout instead of the
published version.

## Examples

Numbered by topic. Every example that talks to a model calls a live OpenAI-compatible API (`OPENAI_API_KEY`, `OPENAI_MODEL`, optional `OPENAI_BASE_URL`); nothing is scripted or answered offline. `strict_schema` makes no model call.

Required env: `OPENAI_API_KEY`, `OPENAI_MODEL`.  
Optional: `OPENAI_BASE_URL`, `OPENAI_API` (`chat_completions` | `responses`).

Which API a model uses (D-I): `OpenAIProvider::api(..)` / `CompatibleProvider::api(..)` first, then
`set_default_openai_api()`, then **Chat Completions** (what nearly every compatible server
implements) for every server, OpenAI included. Choose Responses explicitly with `.api(Responses)`,
`set_default_openai_api(Responses)` or the `openai_responses/<model>` name prefix.
Both APIs stream standard Responses wire events such as `response.output_text.delta` (D-011). The
example harness reads `OPENAI_API` (`chat_completions` | `responses`) to override the choice.
`RunResult::summary()` and the last event of every streamed run, `StreamEvent::RunCompleted`, carry the same `RunSummary`: how the run ended, the final
output (and whether it came from the model's message or from tool results) and the token usage, so a
reader of the event stream alone needs no handle (example `fire_and_forget`).

To talk to a server that needs no key, or to route several servers by model prefix, use
`CompatibleProvider::new(base_url)` (key optional, Chat Completions by default) with
`MultiProvider`: `"local/qwen2.5"`, `"gateway/my-model"`.

The examples live in [`examples/`](./examples) — a workspace member of their own, so they depend
on `opai-agents` the way your project would rather than reaching into the SDK's internals.

Ordered like the web demo's capability checklist, one knowledge point per example. The number is the file's prefix in `examples/src/` (`01_getting_started.rs`); the command takes the bare name.

| # | Example | Checklist group | What it shows |
|---|---------|-----------------|----------------|
| 01 | `getting_started` | — | Minimal `Agent` + `Runner::run` |
| 02 | `streamed` | Conversation and memory | `Runner::run_streamed` events (streaming output) |
| 03 | `memory` | Conversation and memory | `Session` multi-turn memory |
| 04 | `compaction` | Conversation and memory | `CompactingSession` context compaction |
| 05 | `session_resume` | Conversation and memory | Create a session (`file` / `sqlite` / `memory`), talk, terminate, reopen and continue (Rust-only) |
| 06 | `multi_session` | Conversation and memory | One SQLite database hosting many isolated conversations (Rust-only) |
| 07 | `tool_cap_function` | Tools | `#[function_tool]`: a plain function becomes a tool; the tool loop |
| 08 | `tool_cap_typed` | Tools | `FunctionTool::typed`: arguments as a type of your own (field docs, enum, optional field) and a tool built at run time |
| 09 | `tool_cap_structured` | Tools | `#[derive(ToolMeta)]` + `TypedTool`: a stateful tool type with typed arguments and a typed result (Rust-only) |
| 10 | `parallel_tools` | Tools | Parallel tool calls |
| 11 | `tool_timeout` | Tools | Tool timeout (the timeout becomes a tool result) |
| 12 | `tool_recovery` | Tools | Model retries after a tool failure |
| 13 | `capability` | Tools | `Capability`: one bundle of tools and instructions mounted on several agents (Rust-only) |
| 14 | `deferred_capability` | Tools | `CapabilityParts::deferred`: tools stay out of the prompt until the model loads them (Rust-only) |
| 15 | `mcp` | Tools | Local stdio MCP server with a `ToolFilter` |
| 16 | `builtin_tools` | Tools | `opai_agents::tools`: calculator, clock, `file_read`, `web_fetch` and their built-in limits (Rust-only) |
| 17 | `tool_use_behavior` | Tools | `ToolUseBehavior`: end the run on a tool, on named tools, or by your own rule |
| 18 | `tool_choice` | Tools | `ToolChoice` and `reset_tool_choice`: force a tool, any tool, or one by name |
| 19 | `extensions` | Tools | `RunOptions::with` and `FunctionTool::require`: typed dependencies checked before the first turn (Rust-only) |
| 20 | `handoff` | Multi-agent | Multi-agent handoff |
| 21 | `handoff_advanced` | Multi-agent | Handoff arguments, input filter, custom tool name and per-run availability |
| 22 | `agents_as_tools` | Multi-agent | `Agent.as_tool` orchestration |
| 23 | `agents_as_tools_stream` | Multi-agent | `AsToolConfig::on_stream`: watch a sub-agent's output while it runs |
| 24 | `agents_as_tools_context` | Multi-agent | A nested `Agent.as_tool` run inherits the outer run's context; `inherit_context(false)` isolates it |
| 25 | `teams` | Multi-agent | A lead and two parallel teammates with a shared task list (Rust-only) |
| 26 | `hitl` | Safety and governance | `RunOptions::resolve_with` approvals, or the explicit `RunState` JSON resume |
| 27 | `run_state_store` | Safety and governance | `FileRunStateStore`: park a paused run, resume it in another process; signing and expiry (Rust-only) |
| 28 | `always_approve` | Safety and governance | Sticky `always_approve` |
| 29 | `input_guardrail` | Safety and governance | Input guardrail tripwire |
| 30 | `output_guardrail` | Safety and governance | Output guardrail tripwire |
| 31 | `tool_input_guardrail` | Safety and governance | Tool input guardrail (reject a call) |
| 32 | `tool_output_guardrail` | Safety and governance | Tool output guardrail (redact a result) |
| 33 | `verdict_transform` | Safety and governance | `Verdict::Transform`: redact the user's input and keep going (Rust-only) |
| 34 | `builtin_guardrails` | Safety and governance | Ready-made guardrails from `opai-agents-guardrails` (Rust-only) |
| 35 | `structured_output` | Output and observability | `output_type` + typed `final_output_as::<T>()` |
| 36 | `strict_schema` | Output and observability | Strict JSON schemas: the rewrite, what it refuses and the ways out |
| 37 | `run_context` | Output and observability | `RunOptions::context` read inside a tool |
| 38 | `dynamic_instructions` | Output and observability | Instructions generated from the run context |
| 39 | `hooks` | Output and observability | `RunHooks` / `AgentHooks` |
| 40 | `model_middleware` | Output and observability | `ModelMiddleware`: redact and rewrite what is sent to the model (Rust-only) |
| 41 | `usage` | Output and observability | `RunResult::usage` |
| 42 | `tracing` | Output and observability | Custom `TracingProcessor` |
| 43 | `trace_export` | Output and observability | Batched console/JSONL export and metrics (Rust-only) |
| 44 | `console` | Output and observability | Live console: spans and the conversation, in a browser (Rust-only) |
| 45 | `cancel` | Run control | `RunResultStreaming::cancel` |
| 46 | `settings` | Run control | `ModelSettings` temperature + retry, `max_turns` |
| 47 | `model_retry` | Run control | `ModelRetrySettings`: policies, backoff and `retry-after` (a wrapper injects the failures) |
| 48 | `reasoning` | Run control | Typed `Reasoning` effort/summary for either API |
| 49 | `providers` | Run control | `ProviderRegistry`: route model names to several providers (Rust-only) |
| 50 | `context_reducers` | Conversation and memory | `ContextReducer`: rewrite, drop and summarize strategies, `ChainReducer`, your own `ExchangeSelector` (Rust-only) |
| 51 | `long_term_memory` | Conversation and memory | `OffloadToolOutputs` with the `read_offloaded` tool, and `FactMemorySession` + `FactRecall` (Rust-only) |
| 52 | `tool_middleware` | Tools | `ToolMiddleware`: wrap, rewrite or short-circuit a tool call (Rust-only) |
| 53 | `tool_policy` | Tools | `#[derive(ToolMeta)]` annotations: argument constraints, per-call approval, custom failure text (Rust-only) |
| 54 | `fire_and_forget` | Streaming | Read only the event stream; the last event `RunCompleted` gives the outcome, final output and usage (Rust-only) |
| 55 | `multimodal_input` | Conversation and memory | `ContentPart` + `ItemHelpers::user_message`: text, image, audio and file parts in one input item (Rust-only) |

The rest need `OPENAI_API_KEY` and `OPENAI_MODEL` in the environment; `OPENAI_BASE_URL` and
`OPENAI_API` (`chat_completions` | `responses`) are optional.

```bash
cargo run -p opai-agents-examples --example getting_started
cargo run -p opai-agents-examples --example tool_cap_function

OPENAI_API=responses cargo run -p opai-agents-examples --example tool_cap_function

EXAMPLE_INPUT="Translate 'Hello' to French and Spanish." \
  cargo run -p opai-agents-examples --example agents_as_tools
HITL_AUTO=approve cargo run -p opai-agents-examples --example hitl

cargo run -p opai-agents-examples --example structured_output
```

(The `-p opai-agents-examples` is needed because the workspace has more than one default member,
so a bare `cargo run --example` cannot tell which package you mean.)

### Web demo

A local web console (axum + SSE) in its own package, [`demo/web`](./demo/web): one chat box over a
multi-agent network, a capability checklist, and a chaos drawer that injects faults. The
examples above follow its checklist.

```bash
cargo run -p opai-agents-web-demo
# then open http://127.0.0.1:3000
```

Uses a real model, so `OPENAI_API_KEY` and `OPENAI_MODEL` are required (startup fails without
them). Extra variables:

- `DEMO_ADDR` — listen address, default `127.0.0.1:3000`. A non-loopback address prints a warning:
  the demo has no authentication.
- `DEMO_DEBUG` — `1`/`0`. Controls fault injection and `/api/debug/*`. On by default for loopback
  addresses, off otherwise; when off, injected faults in requests are ignored.
- `DEMO_HMR` — `1`/`0`. Live reload of `index.html`: the page is read from disk and the browser
  reloads when the file changes, so front-end edits need no rebuild. On by default in debug builds
  (plain `cargo run`) while debug features are on; release builds serve the embedded copy.

The page has a capability checklist (22 items, lit up as you trigger them) and a debug drawer with
fault presets: LLM errors and retry policies, tool delays and failures, summarizer and session
failures, MCP failures, dropped streams, expired or replayed approvals, and server state reset. The
MCP demo server is this same executable re-run with `--mcp-server`. The demo package builds the
facade's `mcp` feature because of it.

## Standard reference

Vendored tree: [`vendor/openai-agents-python`](./vendor/openai-agents-python) pinned by [`vendor/PINNED_VERSION`](./vendor/PINNED_VERSION) (`v0.23.1`).

```bash
bash scripts/sync_vendor.sh --check
```

(Network note: preferred `git submodule` may fail behind restricted GitHub access; the sync script can download the release tarball.)

## Verification

| Layer | Command |
|-------|---------|
| 0. Format, lints, docs, vendor pin | `cargo fmt --all -- --check` · `cargo clippy --all-features --all-targets -- -D warnings` · `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --all-features` · `bash scripts/sync_vendor.sh --check` |
| 1. ScriptedModel behavior | `cargo test --no-default-features` |
| 1.5 Property tests (generated inputs) | `cargo test --test property_core` |
| 2. OpenAI HTTP contracts (wiremock) | `cargo test` (default features; needs `openai`) |
| 2.5 Whole request bodies (insta snapshots) | `cargo test --test openai_wiremock` |
| SQLite sessions | `cargo test --features sqlite` |
| MCP interoperability (real Python MCP server) | `cargo test --features mcp --test mcp_interop` (needs the venv, skips without it) |
| 3. Python oracle parity | `.venv/bin/python conformance/run_parity.py --check` then `cargo test --test parity_scenarios` |
| 4. Live endpoint smoke (nightly, non-blocking) | `.github/workflows/nightly.yml` |
| 5. Latency benchmarks | `cargo bench` |
| 6. Line coverage ratchet | `.github/workflows/coverage.yml` |

Shared scenarios live in [`conformance/scenarios/`](./conformance/scenarios/). A scenario only
needs `expect` to run; the `.golden.json` produced by the Python oracle is optional and compared
when present. `--check` fails on drift and never overwrites; regenerate deliberately with
`.venv/bin/python conformance/run_parity.py --write-golden` on a machine that has
`openai-agents==0.23.1` installed.

CI runs every layer on Linux and macOS — see `.github/workflows/ci.yml` and
[`docs/CONTRIBUTING.md`](./docs/CONTRIBUTING.md#layers).

## MCP tools

Enable the `mcp` feature. Any [MCP](https://modelcontextprotocol.io) server's tools become tools of
your agent, whichever model you use:

```rust
let server = McpClient::stdio(
    StdioParams::new("npx").args(["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]),
)
.tool_filter(ToolFilter::block(["write_file"]))
.shared();
let agent = Agent::new("files").mcp_servers(vec![server.clone()]);
// ... run the agent ...
server.cleanup().await?;
```

`McpClient::streamable_http(StreamableHttpParams::new(url).header("Authorization", "Bearer ..."))`
reaches a remote server. See D-041 in [`docs/DEVIATIONS.md`](./docs/DEVIATIONS.md).

## Other providers

Use any OpenAI-compatible server by passing its base URL and key:

```rust
let model = Arc::new(OpenAIChatCompletionsModel::new(
    "deepseek-chat",
    std::env::var("API_KEY").unwrap(),
    Some("https://api.deepseek.com/v1"),
));
```

The Chat Completions adapter is checked against the Python converter and tolerates common
deviations (tool calls without ids, list-valued `content`, error chunks in a stream). Things that
only OpenAI accepts, such as `stream_options`, are sent to other servers only when you ask
(`ModelSettings.include_usage`). See D-040 in [`docs/DEVIATIONS.md`](./docs/DEVIATIONS.md).

## Keeping context short

Long chats and tool-heavy runs outgrow the model's context. Everything below is provider-neutral
and built on one trait, `ContextReducer`: it turns a history into a shorter one and reports what
it did. You assemble the strategy, so you also decide what it costs.

| Family | Ready-made | Cost |
|---|---|---|
| Rewrite | `ToolOutputTrimmer` (shorten old tool outputs) | none |
| Drop whole exchanges | `ContextWindowTrimmer` (token / exchange budget), `HeadTail` (first and latest); your own rule is a small `ExchangeSelector` run by `DropExchanges` | none |
| Summarize | `Summarize` over any `Summarizer`: `ModelSummarizer` (free text), `ModelSummarizer::structured` (fixed sections), `HierarchicalSummarizer` (condenses long notes again) | one model call per use |

`ChainReducer` runs several in order; put the free ones first. Dropping reducers never separate a
tool call from its output, and always keep system messages, the summary and the latest exchange.
A custom reducer can be checked with `reducer_contract` (feature `reducer-contract`).

Where it runs is a separate choice:

- **Per call (history untouched):** `reducer_filter(reducer)` as `RunConfig.model.input_filter`.
  The older `into_filter()` of each trimmer and `chain_input_filters` still work.
- **Stored history:** `CompactingSession`. `CompactingSession::new` summarizes with a
  `Summarizer` once the history passes a token or item trigger; `CompactingSession::with_reducer`
  rewrites it with any reducer.

```rust
let session = CompactingSession::new(
    InMemorySession::shared("chat"),
    Arc::new(ModelSummarizer::structured(summary_model)),
)
.trigger_tokens(6_000)
.keep_recent_exchanges(3)
.shared();
```

See the `context_reducers` example for the pieces side by side.

### Keeping things outside the prompt

Two more ways to keep information without keeping it in the context (example `long_term_memory`,
no key needed):

- **Offloaded tool outputs.** `OffloadToolOutputs` (a reducer for a `CompactingSession`) stores the
  full text of an old, bulky tool output in a `BlobStore` and leaves a preview and a reference.
  `offload_capability` gives the model a `read_offloaded` tool to read any part back, from its own
  namespace only. `InMemoryBlobStore` is built in; `FileBlobStore` (feature `sessions`) keeps
  files under a directory named by a digest of the namespace, with `0600` permissions.
- **Long-term facts.** `FactMemorySession` extracts short facts from what the *user* said after
  each save (`ModelFactExtractor`: one model call per save); `FactRecall` is a `ModelMiddleware`
  that puts the relevant facts into the instructions of later calls, in any conversation of the same
  scope. Tool output is never a source, recalled facts are marked as data and are not saved to the
  history, and `FactMemory::list` / `forget` / `forget_all` let a person see and delete what is
  kept. Retrieval is by keywords; implement `FactStore::search` for anything smarter.
  `InMemoryFactStore` is built in; `SqliteFactStore` (feature `sqlite`) keeps facts in a database
  file, one row per fact, scoped by user.

## Compatibility & deviations

- [`docs/TERMINOLOGY.md`](./docs/TERMINOLOGY.md) — what run, turn, session and exchange mean
- [`docs/COMPAT.md`](./docs/COMPAT.md) — support matrix
- [`docs/DEVIATIONS.md`](./docs/DEVIATIONS.md) — intentional differences from Python (must stay current)
- [`docs/IMPROVEMENT-PLAN.md`](./docs/IMPROVEMENT-PLAN.md) — where the SDK is heading: milestones, design decisions, and the improvement backlog
- [`STABILITY.md`](./STABILITY.md) — which parts of the API are stable, and the deprecation policy
- [`CHANGELOG.md`](./CHANGELOG.md) — what changed in each release
- [`docs/MIGRATION-FROM-PYTHON.md`](./docs/MIGRATION-FROM-PYTHON.md) — Python → Rust API mapping and what to write yourself
- [`docs/CONTRIBUTING.md`](./docs/CONTRIBUTING.md) — commit message format and verification
- [`docs/COMPARISON.md`](./docs/COMPARISON.md) — where this SDK differs from the Python one, Rig and ADK-Rust
- [`llms.txt`](./llms.txt) — the docs as one index for coding assistants ([`llms-full.txt`](./llms-full.txt) is the flat file)

HITL is supported as tool-call *resolution*: a call pauses when `needs_resolution` (Python:
`needs_approval`; fixed or dynamic) says so, and the host resolves it on the `RunState` — approve /
reject (with sticky `always_approve` / `always_reject`), or hand back a result produced elsewhere
with `provide_output` (D-048) — including calls inside `Agent.as_tool` nested runs. The Rust
`RunState` JSON schema `openai-agents-rs/4` is a process-local snapshot format and is intentionally **not**
Python 1.18 wire-compatible (D-012) — use one language per durable state store.

## Still out of scope

OpenAI-hosted capabilities (see [Positioning](#positioning)) and the sandbox runtime.

## License

MIT
