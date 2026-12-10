# Run configuration hierarchy: analysis and restructuring

Audience: SDK maintainers evaluating whether to restructure `opai-agents-core`'s run-time
configuration types. Produced after a concrete pain point surfaced while writing
`examples/src/50_context_reducers.rs`: wiring one `input_filter` onto a single call required
passing through four separate types (`ModelOptions` → `RunConfig` → `RunOptions`, with a raw
field assignment in the middle).

> **Status: implemented, then superseded twice more.** Sections 1-5 and 7 describe the analysis
> and the resulting change (shipped as `X-033`, `docs/DEVIATIONS.md`). Section 6's
> `ComposableLayer` fix is also shipped. **Section 8 supersedes the `RunConfig` container itself**:
> after sections 1-7 shipped, the question "why is `RunConfig` a separate type at all" was pushed
> to its conclusion and `RunConfig` was removed entirely (`X-034`). **`ModelPipeline` (section
> 4.1's new name for `ModelOptions`) was later removed too, by the same test applied to a smaller
> group** (`X-038`): no function ever read it as a whole, and its own `.model_opts(edit)` idiom
> reproduced `RunConfig.config(..)`'s whole-value-replace footgun one level down. Its fields
> (`model_ref`, `model_provider`, `model_settings`, `input_filter`) are now directly on
> `RunOptions`; `reasoning_item_id_policy` was pulled out of the group entirely and renamed
> `reasoning_id_policy` -- it governs history encoding, not model selection. Read sections 8 and
> `X-038` before assuming the rest of this document describes the current API — sections 1-7 are
> kept as the record of how the earlier decisions were reached, and their field citations,
> including every `options.model.*` path, are historical.
>
> **`SessionReadPolicy` (section 4.2's new group) was removed too** (`X-040`), by the same test
> again: no function read it as a whole, its `.session_policy(edit)` closure had zero real callers,
> and its two fields were not one concept (`limit` has a session-side default to overlay,
> `input_callback` does not). Its fields are now `RunOptions.session_input_callback` and
> `RunOptions.session_settings`, flat like the model fields.

All claims below are backed by file:line citations or data gathered from the 55 files in
`examples/src/`; nothing is inferred without a citation.

## 1. Field inventory

### 1.1 `Agent` — agent-level defaults

`crates/core/src/agent/mod.rs:139`. Not part of the run/`RunOptions` hierarchy at all; it is the
template a run starts from. Relevant fields for this analysis: `model: Option<ModelRef>`,
`model_settings: ModelSettings` (defaults, merged over by a run's override), plus
`tool_use_behavior`, `output_type`, `input_guardrails`/`output_guardrails`, `hooks: Option<Arc<dyn
AgentHooks>>`, `mcp_servers`, `mcp_config`, `capabilities` (private).

### 1.2 `RunOptions` — per-call parameters

`crates/core/src/run/config.rs:282`, `#[non_exhaustive]`.

| Field | Type | Note |
| --- | --- | --- |
| `max_turns` | `Option<usize>` | default `Some(10)` |
| `run_config` | `RunConfig` | the grouped container, see 1.3 |
| `previous_response_id` | `Option<String>` | |
| `conversation_id` | `Option<String>` | |
| `context` | `Option<ContextValue>` | one typed business value |
| `extensions` | `Extensions` | many typed values |
| `hooks` | `Option<Arc<dyn RunHooks>>` | run-wide lifecycle hooks |
| **`session`** | **`Option<Arc<dyn Session>>`** | **the session object itself** |
| `error_handlers` | `RunErrorHandlers` | |
| `runtime` | `Option<Runtime>` | |
| `cancellation` | `Option<CancellationToken>` | |

Chain methods on `RunOptions` (`run/config.rs:337-525`): `.max_turns()`, `.unlimited_turns()`,
`.config()` (replaces the whole `RunConfig`), `.model()`, `.model_settings()`, `.tune()`,
`.temperature()`, `.max_tokens()`, `.reasoning()`, `.workflow_name()`, `.provider()`, `.tracing(edit)`,
`.tools(edit)`, `.session_opts(edit)`, `.session()`, `.hooks()`, `.previous_response_id()`,
`.conversation_id()`, `.error_handlers()`, `.cancellation_token()`, `.context()`, `.with()`,
`.runtime()`.

### 1.3 `RunConfig` — the grouped container

`crates/core/src/run/config.rs:202`, `#[non_exhaustive]`.

| Field | Type | Group's own fields |
| --- | --- | --- |
| `model` | `ModelOptions` | `model_ref`, `provider`, `settings: Option<ModelSettings>`, `reasoning_item_id_policy`, `input_filter: Option<CallModelInputFilter>`, `middleware: Vec<Arc<dyn ModelMiddleware>>` |
| `tracing` | `TracingOptions` | `disabled`, `workflow_name`, `trace_id`, `group_id`, `metadata`, `include_sensitive_data`, `config: Option<TracingConfig>` |
| **`session`** | **`SessionOptions`** | `input_callback: Option<SessionInputCallback>`, `settings: Option<SessionSettings>` |
| `handoff` | `HandoffOptions` | `nest_history`, `history_mapper`, `input_filter: Option<HandoffInputFilter>` |
| `tools` | `ToolOptions` | `not_found_behavior`, `execution: Option<ToolExecutionConfig>`, `name_collision_policy`, `error_formatter`, `guardrail_blocked_message` |
| `input_guardrails` | `Vec<InputGuardrail>` | |
| `output_guardrails` | `Vec<OutputGuardrail>` | |

Satellite types referenced above: `TracingConfig` (`crates/core/src/tracing/types.rs:9`, exactly
one field: `include_task_and_turn_spans: Option<bool>`) and `SessionSettings`
(`crates/core/src/memory/mod.rs:35`, exactly one field: `limit: Option<usize>`).

### 1.4 `ModelSettings` — request-level tunables

`crates/core/src/model_settings.rs:276`. 22 fields (`temperature`, `top_p`, `max_tokens`,
`reasoning`, `verbosity`, `metadata`, `extra_body`, ... — full list in `docs/COMPAT.md`'s "Model
settings" section). Lives in two places: `Agent.model_settings` (the default) and
`ModelOptions.settings: Option<ModelSettings>` (this run's override, merged over the default).

### 1.5 Existing authoritative mapping

`docs/MIGRATION-FROM-PYTHON.md#runconfig-groups` already maintains a complete
Python-flat-field → Rust-grouped-path table (lines 100-116) and states explicitly (lines 95-98):

> In practice you rarely touch `RunConfig` at all: `RunOptions` chains the common ones (`model`,
> `temperature`, `max_turns`, `reasoning`, `session`, `hooks`, `workflow_name`, `context`, `with`)
> and hands you a closure for each group (`.tracing(..)`, `.tools(..)`, `.session_opts(..)`,
> `.config(..)`).

This sentence is itself evidence for problem #4 below: it lists four per-group closures and
omits two (`model`, `handoff`) — not an oversight in the prose, but an accurate description of a
real gap in the API.

## 2. Confirmed problems

Six problems, each with a code citation. Ordered by how directly they map to something a user
writes, not by severity.

### #1 — `RunOptions.session` and `RunConfig.session` are different types with the same name

- `run/config.rs:304`: `RunOptions.session: Option<Arc<dyn Session>>` — the session object itself.
- `run/options.rs:221`: `RunConfig.session: SessionOptions` — settings for *how* that session is
  read (`input_callback`, `settings: Option<SessionSettings>`).

A reader who sees `.session` in two places near each other has no lexical signal that these are
unrelated concepts at different levels.

### #2 — Two coexisting paths set the same value

`RunOptions::temperature(0.2)` and
`RunOptions::new().config(RunConfig::default().with_model(ModelOptions::new().settings(ModelSettings
{ temperature: Some(0.2), ..Default::default() })))` reach the identical field
(`run_config.model.settings.temperature`). Both are valid, equally discoverable (both are public,
documented methods), and nothing in either signature hints that the other path exists or which
one is "preferred". The examples survey (section 3) shows every example that sets `temperature`
uses the shortcut — the long path has zero real users in this codebase, only theoretical ones.

### #3 — `ModelOptions` and `ModelSettings` read as siblings but are not

`ModelOptions` (`run/options.rs:63`) holds model *routing and I/O-processing infrastructure*:
which provider, which model, an input filter, a middleware pipeline. `ModelSettings`
(`model_settings.rs:276`) holds *request parameters*: temperature, max tokens, and so on.
`ModelOptions.settings: Option<ModelSettings>` is a field of the former holding the latter — a
real containment relationship — but nothing in either name signals "one contains the other" as
opposed to "two unrelated bags of config that happen to both have 'Model' in the name".

### #4 — `RunOptions` provides four per-group edit closures, not six

Confirmed by both the code and the SDK's own migration doc (section 1.5): `.tracing(edit)`,
`.tools(edit)`, `.session_opts(edit)`, `.config(replace-all)` exist; **`.model_opts(edit)` and
`.handoff(edit)` do not**. This is not a design choice recorded anywhere (no `DEVIATIONS.md` entry
explains why `model`/`handoff` are excluded) — it reads as an oversight, and it is the exact gap
that forces the four-layer construction in problem #6.

### #5 — `ModelOptions::input_filter(closure)`'s signature cannot accept an already-built filter

```rust
// run/options.rs:106-115
pub fn input_filter<F, Fut>(mut self, f: F) -> Self
where
    F: Fn(CallModelData) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<ModelInputData, AgentsError>> + Send + 'static,
{ ... }
```

takes a **raw closure** and wraps it. A factory function that already returns the wrapped type —
`reducer_filter(reducer) -> CallModelInputFilter` (`crates/core/src/reducer.rs:175`, where
`CallModelInputFilter = Arc<dyn Fn(..) -> Pin<Box<dyn Future<...>>> + Send + Sync>`) — cannot be
passed to this constructor; its result has to be assigned to the raw field instead:
`model.input_filter = Some(reducer_filter(active))`. Confirmed in the examples survey: this exact
pattern appears in `examples/src/50_context_reducers.rs:252,295`.

### #6 — Reaching `ModelOptions.input_filter` costs four layers of construction

The composite of #4 and #5, observed directly in `examples/src/50_context_reducers.rs`:

```rust
let mut model = ModelOptions::new();                              // layer 1
model.input_filter = Some(reducer_filter(active));                // layer 2 (raw field, see #5)
let options = RunOptions::new()
    .session(store.clone())
    .config(RunConfig::default().with_model(model));              // layers 3-4
```

A reader has to know that `input_filter` lives on `ModelOptions`, that `ModelOptions` is reached
through `RunConfig.model`, that `RunConfig` itself is reached through `RunOptions.config(..)`, and
that `.config()` replaces the *whole* `RunConfig` (so anything else already set on it would be
lost if this were not the first chain call) — four facts to set one field.

### Noted but not elevated to a numbered problem

`TracingOptions` has flat fields (`workflow_name`, `trace_id`, ...) *and* a nested `config:
Option<TracingConfig>` holding one unrelated field (`include_task_and_turn_spans`). This has the
same "flat + nested, confusingly similar name" shape as problem #3, but weaker: `TracingConfig`'s
field doesn't duplicate anything in `TracingOptions`, and the examples survey shows neither
`TracingOptions` nor `.tracing(..)` is used anywhere in the 55 examples — so this is real but
unobserved friction, included in the proposal below at near-zero cost rather than as a headline
problem.

## 3. Examples impact (55 files, via full read)

> File names below are as they were when this survey was taken. `40_model_middleware.rs` has
> since become `40_model_input_filter.rs` (the middleware mechanism itself was removed, X-035), and
> `52_tool_middleware.rs` is now `52_tool_interceptor.rs` (X-005); the counts and the conclusion
> are unchanged.

| Group | Count | Files |
| --- | --- | --- |
| Only use `RunOptions` shortcuts or construct it bare; never touch a `RunConfig` group type directly | **52** | everything except the 3 below |
| Explicitly construct a `RunConfig` group type | **3** | `40_model_middleware.rs`, `50_context_reducers.rs`, `51_long_term_memory.rs` |
| — of which hit the raw-field-assignment pattern (problem #5/#6) | **2** | `50_context_reducers.rs` (lines 252, 295), `51_long_term_memory.rs` (line 114, via `options.run_config.model = ...` bypassing `.config()` entirely) |

All three affected files touch only `ModelOptions`; none construct `TracingOptions`,
`SessionOptions`, `HandoffOptions` or `ToolOptions` directly. `.tracing(..)` and `.session_opts(..)`
(the two closures that *do* exist) are used in **zero** of the 55 files — the friction is
concentrated entirely on the one group (`ModelOptions`) that has no closure.

This means: a restructuring that fixes problems #3, #4, #5 and #6 — all `ModelOptions`-centred —
would change code in exactly 2 of 55 examples (`50_context_reducers.rs`, `51_long_term_memory.rs`,
whose raw-field-assignment workarounds become unnecessary) and improve, without requiring a
rewrite, the 1 file that already uses the long path cleanly (`40_model_middleware.rs`). The other
52 files are untouched because they never reach past the `RunOptions` shortcuts.

## 4. Restructuring proposal

Scope rule applied throughout: every change below closes one of the six numbered problems or the
noted `TracingOptions`/`TracingConfig` friction; nothing is renamed or moved "for its own sake".
`RunConfig`'s own name and its role as a `#[non_exhaustive]`, grouped, wholesale-replaceable
container are **not** changed — the grouping itself (recorded as deliberate in `run/options.rs`'s
file header) is sound; what is broken is two names colliding and two closures missing from an
otherwise-consistent pattern.

### 4.1 Rename `ModelOptions` → `ModelPipeline` (closes #3)

The type's actual job — select a model, route it through a provider, optionally pass its input
through a filter and a middleware chain — is a pipeline, not a parallel settings bag. The new
name stops reading as a sibling of `ModelSettings` and starts reading as what it contains:
`ModelPipeline.settings: Option<ModelSettings>` reads correctly as "this pipeline's settings
override", the same way `Agent.model_settings` reads as "this agent's settings".

- `RunConfig.model: ModelOptions` → `RunConfig.model: ModelPipeline`
- `RunConfig::with_model(ModelOptions)` → `RunConfig::with_model(ModelPipeline)`
- No field inside the type changes name or type in this step.

### 4.2 Rename `RunConfig.session` (the group) to remove the collision with `RunOptions.session` (closes #1)

`RunOptions.session: Arc<dyn Session>` is the more frequently reached field (used in 5/55
examples per section 3) and the more intuitive name for "the session object" — it keeps its name.
The group, which configures *how reads happen*, is renamed to say that:

- Type `SessionOptions` → `SessionReadPolicy`
- Field `RunConfig.session` → `RunConfig.session_policy`
- `RunOptions::session_opts(edit)` → `RunOptions::session_policy(edit)` (also resolves the
  `session` / `session_opts` naming being almost-but-not-quite parallel to `.tracing`/`.tools`)

### 4.3 Add the two missing per-group closures on `RunOptions` (closes #4, and most of #6)

Mirroring the existing `.tracing(edit)` / `.tools(edit)` / `.session_policy(edit)` (4.2) exactly:

```rust
pub fn model_opts(mut self, edit: impl FnOnce(&mut ModelPipeline)) -> Self {
    edit(&mut self.run_config.model);
    self
}

pub fn handoff(mut self, edit: impl FnOnce(&mut HandoffOptions)) -> Self {
    edit(&mut self.run_config.handoff);
    self
}
```

Problem #6's four-layer example collapses to one line, at the same nesting level as every other
group:

```rust
let options = RunOptions::new()
    .session(store.clone())
    .model_opts(|m| m.input_filter = Some(reducer_filter(active)));
```

### 4.4 Add a second `input_filter` constructor that accepts an already-wrapped value (closes #5)

```rust
impl ModelPipeline {
    /// Install an already-built `CallModelInputFilter` (e.g. the output of `reducer_filter(..)`),
    /// as an alternative to `input_filter(closure)` for a raw closure.
    #[must_use]
    pub fn with_input_filter(mut self, filter: CallModelInputFilter) -> Self {
        self.input_filter = Some(filter);
        self
    }
}
```

Combined with 4.3, `examples/src/50_context_reducers.rs`'s two raw-field-assignment sites become:

```rust
RunOptions::new().model_opts(|m| *m = std::mem::take(m).with_input_filter(reducer_filter(active)))
```

or, more simply, by also allowing the closure form to take an owned value and reassign — exact
ergonomics are an implementation detail for whoever lands this; the point proven here is that no
raw field access remains necessary.

### 4.5 Fold `TracingConfig` into `TracingOptions` (closes the noted friction, at near-zero cost)

`TracingConfig` has existed as a separate type solely for a single field
(`include_task_and_turn_spans`). Since it is used in 0/55 examples and `COMPAT.md` already
documents it as `RunConfig.tracing` (`TracingConfig`) under one combined row (line 241), merging
costs nothing observable:

- Remove `TracingConfig` as a public type; move `include_task_and_turn_spans: Option<bool>`
  directly onto `TracingOptions`.
- `TracingOptions::config(TracingConfig)` setter removed; replaced by a direct
  `include_task_and_turn_spans(bool)` setter via the existing `setters!` macro, matching the
  pattern every other field on this type already uses.

### What is deliberately left unchanged

- `RunConfig`'s name, its `#[non_exhaustive]` status, and its role as the wholesale-replaceable
  container via `.config(..)` — the grouping-by-topic design itself is sound (section 1.5); only
  two of its five group names collided with something else.
- `ModelSettings`'s location (`Agent.model_settings` as default, `ModelPipeline.settings` as
  override) — this default/override split is a common, well-understood idiom on its own; it only
  *looked* confusing because of `ModelOptions`'s name, which 4.1 fixes directly.
- The flat shortcuts already on `RunOptions` (`.temperature()`, `.max_tokens()`, `.workflow_name()`,
  etc.) — problem #2 is real but, per section 3, has zero actual competing use in this codebase;
  documenting (not removing) that these are sugar over `.model_opts`/`.tracing` is enough, since
  removing working, idiomatic one-liners used in ~15 examples has a cost this analysis found no
  matching benefit for.

## 5. Documentation alignment

### 5.1 `docs/DEVIATIONS.md` — new entry, draft

Next available id: **X-033** (highest existing is X-032; `D-` numbering is a different series,
currently at D-049, and is used for *behavioural* differences from Python — this change is an
API-shape-only restructuring with no behavioural change, so the `X-` series, used for Rust-only
design choices like X-032's own field merge, is the correct one).

> | X-033 | `ModelOptions` → `ModelPipeline`, `RunConfig.session: SessionOptions` →
> `session_policy: SessionReadPolicy`, `RunOptions::model_opts`/`::handoff` closures,
> `ModelPipeline::with_input_filter`, `TracingConfig` folded into `TracingOptions`
> (`run/options.rs`, `run/config.rs`) | `RunOptions.session` (the session object) and
> `RunConfig.session` (read policy) shared a name; `ModelOptions` read as a sibling of
> `ModelSettings` though it contains it; `RunOptions` had per-group edit closures for 3 of 5
> groups, not 5 — the missing one (`model`) forced constructing `ModelOptions` and the whole
> `RunConfig` by hand for the single most commonly customised thing (an input filter or
> middleware). Renamed/added with no change to run-time behaviour, checked against the existing
> conformance scenarios | *(fill in once implemented: any follow-up found during implementation)* |

This follows the X-032 entry's own format (type/field named in column 2, "what changed and why"
in column 3, "what's still open" in column 4).

### 5.2 `docs/COMPAT.md`

No row text changes required: rows reference Python's flat field names (e.g. `RunConfig.tracing`
(`TracingConfig`) at line 241) and point to `MIGRATION-FROM-PYTHON.md#runconfig-groups` for the
Rust path — only that linked table needs updating (5.3), not `COMPAT.md` itself. One exception:
line 241's `TracingConfig` parenthetical should be removed once 4.5 lands, since that type no
longer exists.

### 5.3 `docs/MIGRATION-FROM-PYTHON.md#runconfig-groups`

The table at lines 100-116 needs:
- `config.model.*` rows: no path changes (field names inside the group are unchanged), but the
  type name in prose (`ModelOptions::model(..)`, `ModelOptions::input_filter(..)`) becomes
  `ModelPipeline::...`.
- `config.session.*` row (line 112) → `config.session_policy.*`.
- `tracing` row (line 111, `config.tracing.config`) removed; its content
  (`include_task_and_turn_spans`) merges into the `tracing_disabled`-style flat rows above it.
- The prose at lines 95-98 listing the four closures (`.tracing(..)`, `.tools(..)`,
  `.session_opts(..)`, `.config(..)`) updated to five: add `.model_opts(..)` and `.handoff(..)`
  and rename `.session_opts(..)` → `.session_policy(..)`.

### 5.4 `docs/STABILITY.md`

No change needed to the file itself — `opai-agents-core` is already `Unstable`
(`STABILITY.md:18`), so this restructuring needs no deprecation cycle. It should still be called
out in the project `CHANGELOG` when implemented, per the `STABILITY.md` convention for any public
API change even at the Unstable level.

## 6. A deeper problem: field duplication caused by merge-logic duplication

Section 2-5 treat the symptom at the shell: names and missing methods on `RunConfig`/`RunOptions`.
This section looks one level down, at a different question: **when the same configuration concept
exists at two levels (an agent's own value, and a value contributed by something mounted on it),
is the duplication a deliberate, necessary modeling choice, or is it there because the code that
merges the two levels was hand-rolled once per field instead of built as one shared mechanism?**
The second case is the deeper smell the first five sections do not reach, because it lives in
*implementation*, not in field names.

### 6.1 The concrete case: `Capability` duplicates `Agent`'s fields, then merges each one differently

`CapabilityParts` (`crates/core/src/agent/capability.rs:42-58`) exists so a reusable bundle (tools,
an instruction paragraph, guardrails, default model settings) can be mounted on any `Agent` with
`Agent::capability`. To do that, it **redeclares five fields `Agent` already has**:

| Field | On `Agent` | On `CapabilityParts` |
| --- | --- | --- |
| tools | `tools: Vec<FunctionTool>` | `tools: Vec<FunctionTool>` |
| instructions | `instructions: Option<Instructions>` | `instructions: Option<String>` |
| input guardrails | `input_guardrails: Vec<InputGuardrail>` | `input_guardrails: Vec<InputGuardrail>` |
| output guardrails | `output_guardrails: Vec<OutputGuardrail>` | `output_guardrails: Vec<OutputGuardrail>` |
| model settings | `model_settings: ModelSettings` | `model_settings: Option<ModelSettings>` |

This half of the duplication is **necessary and not a smell**: an agent's own value and a
capability's contributed value are genuinely different things that must be stored separately (a
capability can be unmounted, swapped, or reused across agents; the agent's own field cannot be
"one of several capabilities"). The module doc's own example (`capability.rs:19-28`) demonstrates
exactly this: the same `CapabilityParts` bundle, `clock`, could be mounted on several different
agents, each keeping its own separate `instructions`/`tools`.

The actual smell is one level down: **each field's "agent's own, then every mounted capability's,
in mount order" merge is a separate, independently hand-written function**, with no shared
mechanism between them:

```233:271:crates/core/src/agent/capability.rs
    pub fn local_tools(&self) -> impl Iterator<Item = &FunctionTool> {
        self.tools
            .iter()
            .chain(self.capabilities.iter().flat_map(|c| c.parts.tools.iter()))
    }

    pub fn all_input_guardrails(&self) -> impl Iterator<Item = &InputGuardrail> {
        self.input_guardrails.iter().chain(
            self.capabilities
                .iter()
                .flat_map(|c| c.parts.input_guardrails.iter()),
        )
    }

    pub fn all_output_guardrails(&self) -> impl Iterator<Item = &OutputGuardrail> {
        self.output_guardrails.iter().chain(
            self.capabilities
                .iter()
                .flat_map(|c| c.parts.output_guardrails.iter()),
        )
    }

    pub fn effective_model_settings(&self) -> std::borrow::Cow<'_, ModelSettings> {
        let mut layers = self
            .capabilities
            .iter()
            .filter_map(|c| c.parts.model_settings.as_ref())
            .peekable();
        if layers.peek().is_none() {
            return std::borrow::Cow::Borrowed(&self.model_settings);
        }
        let mut merged = ModelSettings::default();
        for layer in layers {
            merged = merged.resolve(Some(layer));
        }
        std::borrow::Cow::Owned(merged.resolve(Some(&self.model_settings)))
    }
```

plus a fifth, string-concatenation merge for instructions, written a third way again
(`agent/mod.rs:257-278`, `resolve_instructions`): builds `own` from `self.instructions`, then
appends each capability's paragraph separated by `"\n\n"`.

Four fields, four different merge strategies for what is conceptually one operation ("walk the
agent's own layer, then each capability's, in mount order; combine"): two use `Iterator::chain`
(tools, both guardrail lists), one uses `ModelSettings::resolve` folded over the capability layers
*and then* over the agent's own (a fold, not a chain), and one uses manual string-building with a
separator. **Nothing enforces that a newly added composable field picks the right one of these, or
invents a fifth.** The module doc's own per-field precedence table (`capability.rs:10-17`) is a
symptom of this: it has to spell out five separate precedence rules by hand, because there is no
single rule the reader could point at once and trust for all five.

This is the deeper form of the duplication you asked about: the *field* exists twice because
that part is correct and necessary, but the *merge* exists five times because nothing abstracts
"a layer that can be visited in agent-then-capabilities order." Adding a sixth composable field
(say, a per-capability `tool_use_behavior` override) would mean: add it to `Agent`, add it again to
`CapabilityParts`, and hand-write a sixth merge function — with no compiler-enforced guarantee that
whoever writes it visits capabilities in the same order as the other five, or picks a merge
semantics (chain vs resolve vs concatenate) consistent with the field's actual type.

### 6.2 Why this is not simply "collapse the duplication"

Three structurally identical things were checked and rejected before landing on the proposal below,
because this report's own standard (section 4's "nothing is renamed or moved for its own sake")
applies here too:

- **Merge `CapabilityParts` into `Agent` so there is only one struct.** Rejected: a capability must
  be nameable, mountable on more than one agent, and removable independently of the agent's own
  configuration (`Agent::capability`, `capabilities: Vec<MountedCapability>` at `agent/mod.rs:178`).
  Collapsing the types collapses that independence too.
- **Make the five fields on `Agent` themselves `pub`-nested under a `base: CapabilityParts`-shaped
  field, so `Agent` and `CapabilityParts` share one type.** Rejected, but not on the grounds of an
  earlier draft of this section, which argued from how `crates/teams` happens to use the fields
  today. That argument had the judgment backwards: whether an existing caller's code is itself well
  designed is a separate question from whether the config shape is sound, and should not be allowed
  to anchor the second to the first. Re-examined on the config shape alone, two independent findings
  replace it:
  - **The fields are not type-identical, so nesting is not a mechanical option.**
    `Agent.instructions: Option<Instructions>` (`agent/mod.rs:143`) supports a dynamic, per-run
    closure; `CapabilityParts.instructions: Option<String>` (`capability.rs:46`) is deliberately a
    static paragraph only — a capability's contributed text has no run context to close over.
    `Agent.model_settings: ModelSettings` (`agent/mod.rs:157`) is always present with a default;
    `CapabilityParts.model_settings: Option<ModelSettings>` (`capability.rs:52`) may be absent
    entirely. `agent.base: CapabilityParts` would need `CapabilityParts.instructions` widened to
    `Option<Instructions>` to hold what `Agent` needs — handing every capability the ability to
    close over run context, a capability has never had and was not asked for here. The two structs
    encode the same *concept* with deliberately different *types*; nesting one inside the other
    means weakening whichever side gives way.
  - **Separately, `teammate.rs`'s raw-field use turned out to indicate a real but unrelated gap**:
    `Agent`'s only public API for `tools` is `Agent::tools(mut self, tools: Vec<FunctionTool>) ->
    Self` (`agent/mod.rs:305`), a whole-list replace. `crates/teams/src/teammate.rs:60-83` needs to
    flip one field on tools matching a name (`for tool in &mut agent.tools { tool.needs_resolution =
    ... }`) and append a tool only if no same-named one exists yet
    (`if !agent.tools.iter().any(...) { agent.tools.push(...) }`) — neither operation has a builder
    method, so the raw field is the only way to do either today, not a shortcut around a method
    that already existed. This is worth its own fix (an in-place mutator and/or a
    insert-if-absent helper on `Agent`), independent of whether `CapabilityParts` nests — and,
    once added, would still work unmodified if nesting ever happened later, since a method's
    *signature* does not change when what it reaches into is renamed or moved. It is cited here only
    as a secondary, present-day cost of nesting right now, not as the reason nesting is wrong.
- **Leave it alone because `#[non_exhaustive]`/Unstable allows breaking changes anyway.** Rejected
  as a non-answer: "allowed to break things" is not the same as "there is a benefit that justifies
  breaking them." Section 6.3 gets the same benefit (one merge mechanism, not five) without
  touching either struct's field layout or any direct-field-access call site.

### 6.3 Proposed fix: one shared traversal, zero change to field layout

A private trait abstracts "a layer that contributes composable parts," implemented once for
`&Agent` and once for `&CapabilityParts`:

```rust
/// One layer of composable agent configuration: the agent's own parts, or one mounted
/// capability's. Implemented once for `&Agent` and once for `&CapabilityParts`, so every
/// "agent's own, then each capability's, in mount order" merge is driven by the same traversal
/// instead of being hand-written per field.
trait ComposableLayer {
    fn tools(&self) -> &[FunctionTool];
    fn input_guardrails(&self) -> &[InputGuardrail];
    fn output_guardrails(&self) -> &[OutputGuardrail];
    fn model_settings(&self) -> Option<&ModelSettings>;
}

impl Agent {
    /// The agent's own layer, then each mounted capability's, in mount order.
    fn layers(&self) -> impl Iterator<Item = &dyn ComposableLayer> {
        std::iter::once(self as &dyn ComposableLayer)
            .chain(self.capabilities.iter().map(|c| &c.parts as &dyn ComposableLayer))
    }
}
```

**`instructions` is deliberately excluded from this trait** — a fact this analysis got wrong in an
earlier draft and corrected only once the actual call graph was read, not assumed from the
module doc alone. `agent/deferred.rs` showed a second, *not* uniform family: `visible_local_tools`
and `capability_instructions` both take a `context: &RunContextWrapper` and filter capabilities by
`is_capability_visible` (a deferred capability's tools/instructions are invisible until
`load_capability` names it), and `capability_instructions` additionally injects a generated
"more capabilities can be loaded" catalog paragraph for the ones still unloaded
(`agent/deferred.rs:63-80`). The four fields `ComposableLayer` covers are, by contrast, confirmed
context-free at every one of their call sites (`run/resolve.rs:54`'s agent-graph fingerprint,
`run/agent_loop.rs:233-236`'s upfront `requires` check, and the turn loop's own calls) — and the
module doc states this is intentional, not an oversight: "Guardrails and model settings apply from
the start, so leaving a capability unloaded never bypasses a check" (`capability.rs:120-121`).
Folding `instructions` into the same context-free trait would have silently dropped the
visibility filter and the unloaded-catalog text — a real behavior change dressed up as a pure
refactor. `resolve_instructions` keeps calling `capability_instructions(context)` exactly as it
does today; only the four context-free merges move onto `ComposableLayer`.

Three of the four merge functions become one-line projections over `self.layers()`:

```rust
pub fn local_tools(&self) -> impl Iterator<Item = &FunctionTool> {
    self.layers().flat_map(ComposableLayer::tools)
}
pub fn all_input_guardrails(&self) -> impl Iterator<Item = &InputGuardrail> {
    self.layers().flat_map(ComposableLayer::input_guardrails)
}
pub fn all_output_guardrails(&self) -> impl Iterator<Item = &OutputGuardrail> {
    self.layers().flat_map(ComposableLayer::output_guardrails)
}
```

`effective_model_settings` cannot reuse `layers()` as-is: that iterator is agent-first (correct
for the three append merges above, matching the module doc's "tools: after `Agent::tools`" /
"guardrails: after the agent's own"), but `model_settings`'s precedence runs the other way —
"below the agent's settings" (`capability.rs:10-17`'s table) means the agent's own must be resolved
*last*, overriding every capability's. This was a real ordering bug caught only by re-reading that
table after a first draft of this trait silently reused `layers()`'s agent-first order for every
field, including this one — resolving capabilities' settings over the agent's own instead of under
it. The fix folds the capability layers only, then resolves the agent's own on top:

```rust
pub fn effective_model_settings(&self) -> ModelSettings {
    let base = self
        .capabilities
        .iter()
        .filter_map(|c| ComposableLayer::model_settings(&*c.parts))
        .fold(ModelSettings::default(), |acc, s| acc.resolve(Some(s)));
    base.resolve(Some(&self.model_settings))
}
```

What this buys: adding a seventh *context-free* composable field becomes "add one method to
`ComposableLayer`, implement it twice" — the traversal order and the question "does this field's
merge look like the other four's" stop being things a future author has to get right by
re-deriving them from scratch. What this does **not** touch: `Agent`'s and `CapabilityParts`' field
layout, any direct `agent.tools` access in `teams` or elsewhere, `resolve_instructions`'s own
context-aware logic, and the actual merge semantics of any of the four fields (tools and
guardrails still concatenate; model settings still overlay via `resolve`) — this is a pure
Extract-and-Reuse of the traversal for the fields that actually share one shape, not a behavior
change anywhere.

### 6.4 Checked and found *not* to have this problem: `AsToolConfig`

`AsToolConfig` (`crates/core/src/run/as_tool.rs:70-93`, configuring `Agent::as_tool`) was checked
against the same question and does not have it: its fields (`name`, `description`,
`needs_resolution`, `max_turns`, `on_stream`, `inherit_context`, `context`) do not duplicate
anything on `Agent`, and none of them is merged across a "layer" — each is either independent
config for the wrapper tool itself or an explicit override with no agent-side counterpart to
combine with. This is not a case of the same smell hiding elsewhere; it is evidence the smell is
specific to `Capability`'s "contributes to more than one agent" shape, not a general pattern across
every config struct in the crate.

### 6.5 Broader sweep: every other "same concept at two levels" pair in the crate, checked against
the same question

Section 6.1's finding raised an obvious follow-up: is `Capability` an isolated case, or a pattern
repeated wherever a concept exists at more than one level? Every other pair of structs where the
same field name or concept appears at two levels was located and checked individually — not by
assumption, by reading the merge code. One of these (`Agent.model` vs `RunConfig.model`) was the
example this investigation started from; it turned out to be in the *second* group, not the first.

**Found to have the same smell (N independent hand-rolled merges): none besides `Capability`.**

**Checked and found to be a single, consistent merge point — not a smell, despite the field name
appearing at two structs:**

| Concept | Two levels | Merge site | Why this is fine |
| --- | --- | --- | --- |
| Which model runs | `Agent.model: Option<ModelRef>` vs `RunConfig.model.model_ref` (via `ModelOptions`, reached by `RunOptions::model(..)`) | `run/resolve.rs:162`, one line: `run_config.model.model_ref.as_ref().or(agent.model.as_ref())` | Exactly one `Option::or` fallback, one call site. This is the pair the investigation started from (`Agent::model` vs `RunConfig::with_model`); it is a textbook default/override, not the `Capability` smell. |
| Model request parameters | `Agent.model_settings: ModelSettings` vs `RunConfig.model.settings: Option<ModelSettings>` | `run/turn/tools.rs:153-155`, one line: `agent.effective_model_settings().resolve(options.run_config.model.settings.as_ref())` | `effective_model_settings()` (the `Capability`-layer fold from 6.1) and `.resolve(..)` (the run-level override) are each called from exactly one place in the whole crate (confirmed by searching every call site of both). Two merges chained once, not duplicated anywhere. |
| System prompt | `Agent.instructions` vs each capability's `CapabilityParts.instructions` | `resolve_instructions()`, called from exactly one place (`run/turn_loop/model_call.rs:40`) | Same: one function, one caller. (This merge's *internal* implementation is still one of the five in 6.1 that should move to `ComposableLayer` — the problem there is how it is written, not how many places call it.) |
| Handoff history handling | `Handoff.input_filter` / `.nest_handoff_history: Option<bool>` vs `HandoffOptions.input_filter` / `.nest_history: bool` | `run/turn/handoff.rs:152-161`, two lines next to each other: `h.input_filter.clone().or_else(|| options.run_config.handoff.input_filter.clone())` and `h.nest_handoff_history.unwrap_or(options.run_config.handoff.nest_history)` | Both fields merged in the same function, in the same two idioms (`.or_else()` / `.unwrap_or()`), with a comment citing the exact Python precedence rule being matched. One location, internally consistent. |
| Input / output guardrails | `Agent.input_guardrails` (+ capabilities', via `all_input_guardrails()`) vs `RunConfig.input_guardrails` / `.output_guardrails` | `run/turn_loop/input_guardrails.rs:26-33` and `run/finalize.rs:82-86`, each one line: `run_config.X_guardrails.iter().chain(agent.all_X_guardrails())` | Input and output each merged from exactly one call site, both using the identical `.chain()` idiom in the identical order (run-level first, then agent/capability). Two call sites, not five, and they agree with each other. |
| Lifecycle hooks | `RunHooks` (`RunOptions::hooks`) vs `AgentHooks` (`Agent.hooks`) | N/A — not a merge | Ruled out at a more basic level: these are not two sources for *one* value. Both fire, independently, at different scopes (every agent in the run vs. one agent) with non-overlapping method sets (`lifecycle.rs:32-129`) — already documented as intentional in `examples/AGENTS.md`'s hooks guidance. There is nothing here to merge. |

**The pattern that distinguishes `Capability` from every row above**: every row in the table is a
fixed, two-party comparison (exactly "the agent's value" vs "the run's value"), which only ever
needs a single `.or()`/`.unwrap_or()`/`.chain()` of two things — simple enough that whoever wrote
each one did it consistently without needing a shared abstraction. `Capability` is structurally
different: it folds over an *open-ended, ordered list* (the agent, then zero or more mounted
capabilities), which is a strictly harder traversal to get right by hand every time, and that is
where five independent attempts diverged into four different idioms (`chain`, `chain`, `resolve`
fold, string-join). The fix in 6.3 is scoped to that one structural shape, not applied
speculatively to the two-party cases above, which do not have the problem it solves.

## 7. Summary table

| # | Problem | Fix | Examples touched |
| --- | --- | --- | --- |
| 1 | `RunOptions.session` / `RunConfig.session` name collision | Rename the group to `session_policy: SessionReadPolicy` | 0 (field path `.session` on `RunOptions` is untouched) |
| 2 | Two paths set the same value | Document as sugar; no structural change (zero competing real usage found) | 0 |
| 3 | `ModelOptions` / `ModelSettings` read as siblings | Rename `ModelOptions` → `ModelPipeline` | 3 (type name in explicit constructions) |
| 4 | Missing `.model_opts`/`.handoff` closures | Add both, mirroring existing three | 2 (removes the workaround entirely) |
| 5 | `input_filter` builder rejects pre-wrapped values | Add `ModelPipeline::with_input_filter` | 2 |
| 6 | Four-layer construction to reach `input_filter` | Net effect of 3+4+5 | 2 |
| — | `TracingOptions`/`TracingConfig` similar-name friction | Fold `TracingConfig` in | 0 |
| 7 | Five independent hand-rolled "own + capabilities" merges on `Agent`/`CapabilityParts` | Extract one `ComposableLayer` trait + `Agent::layers()` for the four context-free merges (`tools`/`input_guardrails`/`output_guardrails`/`model_settings`); `instructions` stays separate, since it alone is context-filtered by deferred-capability visibility | 0 (internal to `crates/core`, no public field or example-visible signature changes) |

Total: **3 of 55** example files need any code change for problems 1-6 (`40_model_middleware.rs`
only for the renamed type; `50_context_reducers.rs` and `51_long_term_memory.rs` for the type
rename and to drop their raw-field-assignment workaround). Problem 7 touches no example and no
public field; it is pure internal consolidation inside `crates/core/src/agent/`. No change to
run-time/request behaviour anywhere in this proposal — every fix is a name, an added constructor,
or (problem 7) a reuse of existing logic through one shared path instead of several.

## 8. Superseding decision: remove `RunConfig` entirely (shipped as X-034)

Sections 2-7 kept `RunConfig` as the container and fixed the names and methods inside and around
it. A later question pushed past that: **why is there a container at all?** The analysis below
answers it from this codebase's own use, not from Python's shape.

### 8.1 What `RunConfig` was actually used for

Three checks, each answerable from the code as it stood:

1. **Was any `RunConfig` ever consumed as a whole?** No. Every function that accepted one read a
   single field: `resolve_model(agent, run_config)` used only `run_config.model`
   (`run/resolve.rs`), `format_tool_error(run_config, ..)` only `run_config.tools.error_formatter`
   (`run/tools/plan.rs`), `resolve_blocked_message(run_config, ..)` only
   `run_config.tools.guardrail_blocked_message` (`run/config.rs`). Each signature could have taken
   just that field.
2. **Was one ever built once and reused across runs?** No. Nothing in `crates/`, `examples/` or
   `demo/` constructs a `RunConfig`, holds it, and applies it to more than one `RunOptions`.
3. **What did the whole-value operations actually do?** `RunOptions::config(RunConfig)` replaced
   every group at once — the documented footgun. `RunConfig::with_model`/`with_tracing`/etc. only
   ever served that same whole-value pattern, which had no other caller.

So the container had no use that its seven fields, placed directly on `RunOptions`, would not
serve — and it had one real cost: a level of nesting that produced the name collisions and the
four-layer construction this whole document is about.

### 8.2 The design that shipped

`RunConfig` is gone. `RunOptions` holds its seven fields directly, alongside the fields it already
had. Two consolidations came with it:

- **`RunOptions.context` merged into `extensions`.** `RunContextWrapper::new` already inserted
  `context` into the same `Extensions` map under its own type (`run_context.rs`), so the field was
  a second name for the same storage. `.context(v)` is now sugar for `.with(v)`; no test or
  behaviour depended on `context` beating a same-typed `.with(..)`.
- **`TracingOptions.disabled: bool` → `Option<bool>`.** `None` inherits the `Runtime`'s own switch,
  `Some(_)` overrides it — the precedence the old `bool` could not express, and the same shape
  `include_task_and_turn_spans` already used.

Everything below the groups is unchanged: `ModelPipeline`, `TracingOptions`, `HandoffOptions`,
`ToolOptions` and `SessionReadPolicy` stay as `#[non_exhaustive]` builders, and the
`.model_opts(..)` / `.tracing(..)` / `.handoff(..)` / `.tools(..)` / `.session_policy(..)` edit
closures now edit `RunOptions`'s own fields directly.

### 8.3 Groups that were considered and rejected

The temptation after removing one container is to add new ones for tidiness. Each was rejected on
the same test section 8.1 applies to `RunConfig` — a group is worth a level of nesting only if it
holds enough related fields that the group's name carries information the field names do not:

| Candidate group | Fields | Rejected because |
| --- | --- | --- |
| `limits { max_turns, cancellation }` | 2 | Two unrelated things (a bound, a handle); the name restates them |
| `server_conversation { previous_response_id, conversation_id }` | 2 | Both names are self-explanatory; no lookup benefit |
| `memory { session, session_policy }` | 2 | The original collision is solved by putting both on `RunOptions`, adjacent and differently named — a wrapper does not add anything |
| `reactions { hooks, input_guardrails, output_guardrails, error_handlers }` | 4 | The four are related (caller-supplied code invoked around the run) but the name would only restate them; documented instead of nested |

`runtime: Option<Runtime>` also stays a plain field: it describes *where* the run executes
(provider defaults, tracing processors, handoff markers), not *how* this call is configured, so it
has nothing to merge with.

### 8.4 Verification

Full `cargo build`/`cargo clippy --workspace --all-targets`/`cargo test --workspace` after the
change. Swapping a whole `let mut config = RunConfig::default(); config.x = ...; options.run_config
= config;` block for direct field assignment on `options` removed a step at ~30 call sites in
`crates/facade/tests/` without changing what any of them asserted, with the two tests that existed
to pin the container itself (`behavior_runner.rs`'s chain-vs-assignment test) rewritten to pin the
groups' chain-vs-assignment equivalence in the same way.
