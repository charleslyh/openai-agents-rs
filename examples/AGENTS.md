# opai-agents-examples

The 55 runnable examples in `src/`, plus `src/common/` (the printer and the model/env helpers).
They are user-facing code: they depend on the facade the way a user's project does, and they are
what a reader copies from.

## The one rule

**An example teaches how, when and why to use the SDK — not how the SDK is implemented.**

Every other rule below is a test for that one. When in doubt, ask: *a user reading this file, at
the moment they need this capability, learns something they can act on — or are they being shown
machinery they never touch?*

## Tests a change has to pass

- **No call the user would never write.** If the example invokes a function only to show what the
  SDK does internally, it goes. `AgentOutputSchema::of::<T>()` already runs the strict-schema
  rewrite; an example that calls `ensure_strict_json_schema` by hand to "prove it" is showing
  plumbing, and it was removed from `36_strict_schema.rs` for exactly that reason.
- **A public function used as proof is still proof.** `file_read::resolve` / `web_fetch::is_reachable`
  are legitimately public, but calling them to re-confirm what the agent's transcript already
  showed is not a lesson. Keep the call only once the comment states the real use — validating a
  caller-supplied path or address before an agent is involved (`16_builtin_tools.rs`).
- **"Real proof" wording is a smell.** Comments that call something *evidence* or *proof* are
  usually describing the machinery. Say instead why a user in production wires that hook up
  (monitor a summarizer's output; confirm a run really shrank its input — `04_compaction.rs`).
- **No dead code borrowed from another example.** `54_fire_and_forget.rs` carried a
  `rewritten_by()` branch the agent could never reach. If it cannot fire here, it does not belong.
- **Independent facets are not steps.** Two sections that answer unrelated questions must not be
  named `step1` / `step2`, and the module doc must say they are independent. `36_strict_schema.rs`
  names its three functions after the question each answers (`when_a_type_refuses_to_be_strict`,
  `three_ways_to_fix_a_refusal`, `bad_replies_are_caught_too`) and states that only the second
  responds to the first.
- **Answer the reader's next question, not just the API's.** The valuable comment is the non-obvious
  consequence, especially where the answer changes a decision:
  - a timed-out tool stops advancing but its already-sent side effects are not undone
    (`11_tool_timeout.rs`);
  - "input guardrail runs alongside the model call" does not mean the first call is not billed
    (`29_input_guardrail.rs`);
  - `cancel(Immediate)` stops your reader, not necessarily the provider's billing
    (`45_cancel.rs`);
  - a handoff passes the full history by default, tool noise included (`20_handoff.rs`);
  - a middlewared cache keyed only on arguments leaks across tenants (`52_tool_middleware.rs`);
  - why non-strict mode exists at all, and what `additionalProperties: false` does, with a link to
    the JSON Schema reference (`36_strict_schema.rs`).
- **Back a claim before writing it.** A comment asserting SDK behavior is worth reading only if it
  is true. Read the implementation (`crates/core/src/...`) first; where it is cheap, make the
  example demonstrate the claim instead of asserting it. Do not write "the SDK does X" from
  inference.

## File shape

```
//! <Capability>: what problem it solves and when you would reach for it
//!
//! <Optional: the one awkward question the reader will ask, answered head-on>
//!
//! Observe: <what the program prints, and what that tells you>
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example <target>
//! ```
```

- The module doc leads with the problem, never with a list of calls. A first line that reads
  "Shows how to call `X`" is usually a miss; "Shows how to keep a hanging tool from hanging the
  run" is the shape to copy.
- `Observe:` describes the *observable outcome*, so a reader can tell a working run from a broken
  one without reading the code.
- Use the predominant API style. `#[function_tool]` unless there is a reason not to
  (`37_run_context.rs` used a hand-built `FunctionTool::typed` with a `()` args tuple to say "no
  model-visible parameters"; `#[function_tool] async fn f(ctx: ToolContext)` says it better and
  matches the other tool examples).
- Order for reading: types and constants first, then the helper/facet functions in the order the
  reader meets them, then `main` **last**. `main` should read as an outline of the lesson.
- Prefer two named facet functions over one 100-line `main` that mixes setup, orchestration and
  formatting (see the `span_export` / `cost_report` / `summary_line` split in `43_trace_export.rs`).
- An example that needs no network must say so and must stay runnable without a key
  (`36_strict_schema.rs`: "It needs no key and makes no request").

## Mechanics

- `src/NN_name.rs`. The `NN_` prefix orders the directory and the "web demo" checklist groups;
  `name` in `Cargo.toml` is the bare identifier, so the command is `--example name`.
- Adding or removing a file means editing `[[example]]` in `examples/Cargo.toml` **and** running
  `python3 scripts/renumber_examples.py`. Auto-discovery is off (`autoexamples = false`).
- One example per knowledge point; only closely related ideas share a file.
- Print through `common::print` (`print::user`, `print::run_items`, `print::tag`, ...). Do not
  `println!` a transcript by hand; the shared printer is what keeps the 55 outputs comparable.
- `examples/` activates the facade's `openai` feature whenever it builds, which is why the root
  manifest keeps `default-members = ["crates/*"]`.

## Verify before committing

```bash
cargo fmt --all
cargo clippy -p opai-agents-examples --all-targets -- -D warnings
cargo build -p opai-agents-examples --examples   # CI does this; it catches public API breaks
cargo run -p opai-agents-examples --example <the one you touched>
```

There are no automated tests for the examples; the build plus a run is the safety net, so a
comment-only change still has to compile, and a claim you cannot verify at runtime is one you
should not write.
