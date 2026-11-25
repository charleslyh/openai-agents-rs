# Survey: terminal events in streamed agent runs

Question: when a caller does not block on `Runner::run` (SSE, fire-and-forget), how does it learn how the
run ended, what the answer was, and what it cost, from the event stream alone? And when a tool result
is the final answer (`StopOnFirstTool` and friends), does any SDK synthesise an assistant message?

Sources are the public docs and, for the Python baseline, the pinned source (`v0.23.1`), read in
November 2026. Where a page could not be read, the row says so instead of guessing.

## 1. Findings by SDK

| SDK | Explicit end event in the stream | What the end carries | Outcome kinds visible in the stream |
|---|---|---|---|
| openai-agents-python (baseline) | No. `QueueCompleteSentinel` closes the queue and carries nothing. | Nothing. `final_output`, `context_wrapper.usage`, `is_complete`, `interruptions` are read from the result object afterwards. Usage only goes to the tracing span. | None. Completed, interrupted and cancelled all end the iterator; errors are raised after the sentinel. |
| openai-agents-js | No. `stream.completed` is a promise on the handle. | Read from the handle: `finalOutput`, `interruptions`, `cancelled`, `state`. | None in the stream; the handle says it. |
| Vercel AI SDK `streamText` | Yes: `finish-step` and `finish` parts, plus `abort` and `error` parts. | `finishReason` (`stop`, `length`, `content-filter`, `tool-calls`, `error`, `interrupted`, `other`), `usage`, `totalUsage`, `response.id`, `stoppedBy`. | Yes, in the stream. |
| Claude Agent SDK | Yes: a final `ResultMessage`. | `subtype` (`success`, `error_during_execution`, `error_max_turns`, `error_max_budget_usd`, ...), `is_error`, `num_turns`, `duration_ms`, `session_id`, `total_cost_usd`, `usage`, `result`. | Yes, as `subtype`. |
| Pydantic AI `run_stream_events` | Yes: the last event is `AgentRunResultEvent`. `FinalResultEvent` only says the final result has started. | `result.output`; usage is on the run handle (`usage`), not documented on the event. | Cancellation raises `RunCancelled`. |
| Google ADK | No end event. `event.is_final_response()` marks the answer; `turn_complete` marks the turn. | `error_code`, `error_message` on the event; usage and finish reason live on the underlying `LlmResponse`. | Partly (`error_code`). |
| LangGraph | No. The iterator ends; the last `values` chunk is the final state. | Interrupts appear in the stream (`__interrupt__` / `interrupts`). Usage is not part of the stream. | Interrupts only. |
| Rig, ADK-Rust | Not verified: the docs.rs and source pages could not be fetched (404). Not used in the decision. | | |

## 2. A tool result that is the final answer

| SDK | Message item created? | In the history/session? | How the UI is told |
|---|---|---|---|
| openai-agents-python | No. Only `ToolCallOutputItem`; the answer lives in `NextStepFinalOutput`. A message item is created only for a model refusal or an invalid structured output handler. | No assistant message. | `final_output` on the result. |
| openai-agents-js | No. `RunToolCallOutputItem` only; `finalOutput` is `toSmartString(output)`. | Session write records the tool output item, not a message. | `finalOutput` on the result. |
| Google ADK | No. With `skip_summarization` the function-response event is the final response. | The function-response event. | The UI must display the raw tool result itself (the docs show this branch). |
| Here, today | No (matches the baseline). | No. | `final_output`, and only after `Runner::run` returns. |

Both OpenAI SDKs agree: the tool output is never rewritten into an assistant message. The only gap
relative to the baseline is the stream, where the answer reaches a streaming consumer only through a
`tool_output` item it cannot tell apart from an intermediate result.

## 3. What the survey says

1. The baseline has no terminal event, and that is the gap, not a design to copy. Its stream ends with a
   sentinel that carries nothing, so a consumer must keep the handle to learn the result. The JS SDK
   has the same shape (`completed` promise).
2. SDKs that are used behind SSE (Vercel, Claude Agent SDK, Pydantic AI) all ended up with an explicit
   last event. The fields that recur are: how it ended, the answer, token usage, number of turns,
   a response or session id, and an error.
3. Ending kinds are a closed set in every one of them: success, interrupted/cancelled, error, turn limit.
   Vercel and Claude use one field (`finishReason`, `subtype`), not several booleans.
4. Nobody synthesises an assistant message for a tool-ended run. Google ADK, which does have a final
   response notion, leaves the UI to render the raw tool result. So adding a message here would be a
   deviation from both OpenAI SDKs and would change `new_items` and session history.
5. Usage is reported as an aggregate over the run (`totalUsage` in Vercel, `usage` in Claude), with a
   per-step figure kept separate. Claude cautions that `usage` covers the main loop only and points to a
   per-model breakdown for accounting. We already keep `request_usage_entries` on the snapshot, so the
   event should carry the aggregate and leave the breakdown to the snapshot.
6. Cancellation and failure need a terminal event too, or an SSE bridge cannot tell "finished" from
   "connection dropped". Vercel does this with `abort` and `error` parts; Claude with an `error_*`
   subtype.

## 4. Decisions taken from it

- Add `StreamEvent::RunCompleted(Box<RunSummary>)`, the last event of every streamed run. A Rust-only
  extension (`X-027`): the baseline's stream has no equivalent, so nothing existing changes for code
  that ignores it.
- One structure for both modes: `RunResult::summary()` returns the `RunSummary` that a streamed run wraps in
  `RunCompleted`. The event only wraps; no second set of names.
- `RunSummary { end, usage, last_agent_name, turns, last_response_id }`. The SDK states only what a
  reader of the event stream cannot derive itself; whether and how to render is the caller's decision.
  The caller's own turn limit is not included.
- `end` is an enum that carries its data, so "failed but has a final output" cannot be represented:
  `Completed(FinalOutput)`, `Interrupted { interruptions }`, `Cancelled`, `Failed(RunFailure)`.
  Cancelling immediately and after the turn look the same to the reader.
- `FinalOutput { value, origin, rewritten_by }`. `value` is what `RunResult.final_output` holds (after
  output guardrails and transforms). `origin` is `Message` (already streamed as message events) or
  `ToolResults { call_ids }`. `rewritten_by` names the output guardrail that transformed the value.
  The last two stay separate fields: a tool-sourced answer can also be rewritten.
- `RunFailure { kind, message }` with `ErrorKind::{MaxTurns, Guardrail, Other}` instead of
  `AgentsError`, because stream events must be `Clone`.
- A failed run still sends the existing `Err` first, then a `Failed` summary, so the bridge needs only one
  terminal event. `CancelMode::Immediate` aborts the background task, so the handle emits `Cancelled`.
- Do not write a synthetic assistant message into `new_items` or the session for tool-ended runs. It
  contradicts both OpenAI SDKs and the existing test `stop_on_first_tool_records_every_tool_output`.
  Streaming consumers get the answer from `RunEnd::Completed`; applications that replay from a
  session and want the reply persisted append it themselves.
