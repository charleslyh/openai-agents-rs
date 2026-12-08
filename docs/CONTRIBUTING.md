# Contributing

## Commit messages (required)

Use compact single-line subjects:

```text
type(module): description
```

| Part | Meaning |
|------|---------|
| `type` | `feat` / `fix` / `docs` / `test` / `refactor` / `chore` / `ci` / `perf` |
| `module` | Area touched (`agents`, `runner`, `tool`, `tracing`, `openai`, `parity`, `vendor`, `ci`, …) |
| `description` | **What** you did and **why** (motivation), not a bare file list |

Examples:

```text
feat(runner): add max_turns enforcement to match Python DEFAULT_MAX_TURNS and fail closed on loops
fix(openai): send Responses tools in request body so wiremock parity catches schema drift
docs(deviations): record D-010 vendor tarball pin because GitHub submodule clone is unreliable here
```

This convention is also enforced for agents via [`.cursor/rules/commit-messages.mdc`](../.cursor/rules/commit-messages.mdc).

## Workspace structure

The repo is a Cargo workspace. Do not add to `opai-agents-core` what belongs in an extension
crate, and do not reach from one extension crate into another.

One exception, dev-only: `opai-agents-teams` may list `opai-agents-testing` under
`[dev-dependencies]` (by path, no version) so its tests use the shared `ScriptedModel`. Dev
dependencies are counted by `scripts/check_module_deps.py` because core's *own* tests must not
use an extension: two copies of core would be linked and the types would stop matching. An
extension crate is an outside user of core, so it links the same copy as `testing` does and the
problem does not arise. The list is `DEV_ONLY_DEPS` in the script; it gets no entry for core.

| crate | holds |
| --- | --- |
| `opai-agents-core` | agents, tools, handoffs, guardrails, the run loop, sessions, tracing, context trimmers. No HTTP, no database, no child processes, and **no features** |
| `opai-agents-openai` | the OpenAI provider and the Responses / Chat Completions adapters (facade feature `openai`, on by default) |
| `opai-agents-mcp` | the MCP client and its two transports (facade feature `mcp`, **off** by default) |
| `opai-agents-sessions` (feature `sqlite`) | `SqliteSession` (facade feature `sqlite`) |
| `opai-agents-testing` | `ScriptedModel` and item builders |
| `opai-agents-macros` | `#[function_tool]` |
| `opai-agents` (facade) | re-exports everything, installs the default model provider |
| `opai-agents-examples` | the runnable examples, at the repository root in `examples/`. Not a default member: it turns on the facade's `openai` feature, which would defeat `cargo test --no-default-features` |

Two traps worth knowing:

- Run an example with `cargo run -p opai-agents-examples --example getting_started`. A bare
  `cargo run --example getting_started` fails: the workspace has more than one default member, so cargo
  cannot tell which package you mean.
- Build them with `cargo build -p opai-agents-examples --examples`; CI does this so a breaking
  change to the public API cannot land unnoticed.

Two more, about features:

- `mcp` is off by default, so `cargo test --test mcp_interop` compiles to zero tests and **still
  passes**. Always pass `--features mcp` explicitly.
- `#[function_tool]` expands to `opai_agents::…` paths and emits
  `#[serde(crate = "opai_agents::serde")]`. Inside the workspace that path does not resolve, so
  tests there must pass the macro's `crate = "..."` override.

Each crate carries an `AGENTS.md` with its own boundary rules and traps
(`crates/*/AGENTS.md`) — read it before changing that crate. The examples are a crate too, but a
different kind of code: `examples/AGENTS.md` records what makes an example worth reading (teach
how/when/why to use the SDK, not how it is implemented), and it applies to any change under
`examples/`.

## Verification before PR

Before changing a crate, read its `AGENTS.md` (`crates/*/AGENTS.md`): it records that crate's
boundary rules and the non-obvious traps. Before changing an example, read
[`examples/AGENTS.md`](../examples/AGENTS.md).

```bash
bash scripts/sync_vendor.sh --check
python3 scripts/check_module_deps.py
python3 scripts/check_runner_api.py
cargo fmt --all
cargo clippy --all-features --all-targets -- -D warnings
cargo test --no-default-features
cargo test --all-features
```

Fast local loop (while iterating; CI runs the full set above):

```bash
cargo test --all-features --lib --bins --tests
cargo check --no-default-features --all-targets
```

This skips the 34 examples and doctests, and does not run the `cfg(not(feature = ...))`
runtime paths. Run the full set before opening a PR. Do not add `--workspace`: it pulls in
`examples` and `demo/web`, which enable `openai`, so `--no-default-features` would no longer
test a build without the HTTP client (CI omits it for the same reason).

Python oracle (parity scenarios; needs Python >= 3.10 and [uv](https://docs.astral.sh/uv/)):

```bash
bash conformance/setup_venv.sh                       # .venv with the vendored SDK, Python 3.12
.venv/bin/python conformance/run_parity.py --check   # fail on drift; never overwrites
cargo test --test parity_scenarios
```

Regenerating a golden is a deliberate act, never part of `check`:

```bash
.venv/bin/python conformance/run_parity.py --write-golden
```

### Layers

| Layer | What it guards | Command |
|-------|----------------|---------|
| 0 | Module dependency direction, facade `Runner` mirror, format, lints, intra-doc links, vendor pin | `python3 scripts/check_module_deps.py`, `python3 scripts/check_runner_api.py`, `cargo fmt --all -- --check`, `cargo clippy --all-features --all-targets -- -D warnings`, `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --all-features`, `bash scripts/sync_vendor.sh --check` |
| 1 | `ScriptedModel` behavior, no HTTP client in the build | `cargo test --no-default-features` |
| 1.5 | Invariants over generated inputs | `cargo test --test property_core` |
| 2 | OpenAI HTTP contracts via wiremock | `cargo test` / `cargo test --all-features` |
| 2.5 | The whole request body, so a drift in an unasserted field is still reviewed | `cargo test --test openai_wiremock` (`crates/facade/tests/snapshots/`, insta) |
| 3 | Python oracle parity + MCP interop (two implementations over the wire) | `run_parity.py --check`, `cargo test --features mcp --test parity_scenarios --test mcp_interop --test chat_convert_parity` |
| 4 | A live provider still accepts what we send (nightly, non-blocking) | `.github/workflows/nightly.yml`, needs `OPENAI_API_KEY` / `OPENAI_MODEL` secrets |
| 5 | Per-turn latency and session cost | `cargo bench` |
| 6 | Line coverage does not drop | `.github/workflows/coverage.yml` (`--fail-under-lines`, a ratchet) |

`.github/workflows/ci.yml` runs layers 0–3 on Linux and macOS.

Regenerating an insta snapshot is deliberate, like a parity golden:

```bash
INSTA_UPDATE=always cargo test --test openai_wiremock   # writes crates/facade/tests/snapshots/*.snap
# or: cargo insta review
```

### The clippy backlog

`cargo clippy` runs with `-D warnings`, so **any new lint fails CI**. The lints already present
when the gate was added live in `[workspace.lints]` in `Cargo.toml`, each with a count and a
reason. That list must only ever shrink; when you clear one, delete its line and re-run to make
sure nothing else was hiding behind it.

A scenario is a JSON file in `conformance/scenarios/`. It may script handoff targets
(`agent.handoffs`), failing tools (`tools[].error`) and expect a Python exception class
(`expect.error`). Every behavior fix should add a scenario that both sides run.

See [COMPAT.md](./COMPAT.md) for the support matrix and [DEVIATIONS.md](./DEVIATIONS.md) for the
recorded differences from Python.

## Keeping the compatibility records honest

The matrix and the deviation log are what make this port trustworthy, and they go stale silently:
an audit found `COMPAT.md` claiming 19 `ModelSettings` fields when the struct had 22, and listing
`extra_query` / `preserve_raw_usage` / `ModelStep.retry_advice` as "not ported" after they had been.
So a change to behaviour or to the public API is only finished when the record moves with it:

- Changing observable behaviour of the run loop, tools, handoffs, sessions or retries → update
  `DEVIATIONS.md` (new `D-NNN`, or edit the existing row) in the same commit.
- Adding or removing a public API, or changing what a capability supports → update `COMPAT.md` in
  the same commit.
- Adding a Python-side check (an oracle script, a parity scenario) → say so in the row it pins.

A useful check before opening a PR: does anything `COMPAT.md` calls "not ported" actually exist in
`crates/` now, and does every `D-NNN` referenced anywhere still have a row?
