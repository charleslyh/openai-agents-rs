//! Narrates a run while it happens, from the runner's hooks instead of the model.
//!
//! An example that only wants to show a concept should not have to print the conversation around
//! it. Install [`Narrator`] with
//! `RunOptions::new().hooks(Narrator::new())` (import `common::narrator::Narrator`); narration uses the same
//! writer and layout as every other example output (`print::Printer`).
//!
//! It uses the run-level and per-turn events of [`RunHooks`]:
//! * `on_run_start`: the user's input (`[user]`) before anything else, so input stopped by an
//!   input guardrail is shown too;
//! * `on_llm_start`: the results of the tools the previous response asked for
//!   (`[n][tool][..] respond`) before a model call, and optionally (see [`Narrator::raw_request`])
//!   the request body about to be sent;
//! * `on_llm_end`: the agent header, reasoning, the model's text, the tool calls it asked for
//!   (`[n][tool][..] request`), and an optional `[n][usage]` line ([`Narrator::usage`]).
//!
//! `on_run_end` is available for hooks that need the outcome; this narrator prints nothing there.
//! The `[user]` line shows the original input, while `on_llm_start` sees it after filters and
//! middleware. The agent name comes from the hooks, so a handoff needs no per-agent setup. A
//! nested run (`Agent::as_tool`) starts with default options, so it does not inherit the hooks.
//!
//! Streaming is narrated by `stream::Printer` from the event stream; stream with `Runner` directly
//! and without these hooks.
//!
//! # What it does not print
//!
//! * a run that ends on tool results, because no further model call follows them;
//! * the final value after an output guardrail rewrote it, structured output as pretty JSON,
//!   errors, and the usage of the whole run.
//!
//! An example that depends on those prints them itself. All narrators share one printer, so the
//! agents of one run read as one conversation; runs that overlap in time can interleave.

use std::io::{Stdout, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use opai_agents::{
    Agent, FunctionTool, InputLike, ModelResponse, ModelSettings, RunContextWrapper, RunHooks,
    Usage,
};
use serde_json::Value;

use super::print::{self, Printer};
use super::ExampleApi;

/// One printer for every narrator, so a handoff continues the same transcript.
static NARRATION: Mutex<Option<Narration<Stdout>>> = Mutex::new(None);

/// Prints the conversation of a run. Install it with `RunOptions::hooks`.
#[derive(Default)]
pub struct Narrator {
    usage: AtomicBool,
    raw_request: AtomicBool,
}

impl Narrator {
    /// A narrator with every optional line off. Returns an `Arc` because `RunOptions::hooks`
    /// takes one.
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// Print one `[n][usage]` line with the tokens of each model call, after its text and tool
    /// requests. Providers usually report tokens only when `ModelSettings::include_usage` is set;
    /// without it the line reads all zeros.
    pub fn usage(&self, on: bool) -> &Self {
        self.usage.store(on, Ordering::Relaxed);
        self
    }

    /// Print one `[n][request]` block with the request body about to be sent, before a model
    /// call, to let the actual wire-level protocol be inspected (e.g. that an enum field really
    /// carries its `enum` restriction).
    ///
    /// `tools` is rendered with the exact method the SDK itself calls to build the wire tool
    /// definitions (`FunctionTool::to_function_tool_param` for the Responses API,
    /// `FunctionTool::to_chat_tool` for Chat Completions, chosen from `OPENAI_API` like
    /// `common::model()` does), so its JSON Schema — including any `enum` — is exactly what
    /// reaches the model. `input`/`instructions` are the literal arguments the turn loop hands to
    /// the model adapter: for the Responses API these become the request's `input`/`instructions`
    /// fields verbatim; for Chat Completions they are translated into `messages` by the adapter,
    /// a step this preview does not reproduce. `model_settings` (temperature, tool_choice, ...)
    /// are not included: see [`crate::common`] for how examples configure them.
    pub fn raw_request(&self, on: bool) -> &Self {
        self.raw_request.store(on, Ordering::Relaxed);
        self
    }
}

#[async_trait]
impl RunHooks for Narrator {
    async fn on_run_start(&self, _agent: &Agent, input: &InputLike) {
        let text = match input {
            InputLike::Text(text) => text.clone(),
            InputLike::Items(items) => items
                .iter()
                .rev()
                .find(|item| item["role"] == "user")
                .map(print::item_text)
                .unwrap_or_default(),
        };
        narrate(|narration| narration.start(&text));
    }

    async fn on_llm_start(
        &self,
        _context: RunContextWrapper,
        _agent: &Agent,
        system_prompt: Option<&str>,
        input_items: &[Value],
        _model_settings: &ModelSettings,
        tools: &[FunctionTool],
    ) {
        narrate(|narration| narration.before(input_items));
        if self.raw_request.load(Ordering::Relaxed) {
            let body = request_preview(system_prompt, input_items, tools);
            narrate(|narration| narration.request(&body));
        }
    }

    async fn on_llm_end(
        &self,
        _context: RunContextWrapper,
        agent: &Agent,
        response: &ModelResponse,
    ) {
        let usage = self
            .usage
            .load(Ordering::Relaxed)
            .then_some(&response.usage);
        narrate(|narration| narration.after(&response.output, &agent.name, usage));
    }
}

/// The request body as the active example API (`OPENAI_API`) would send it. See
/// [`Narrator::raw_request`] for exactly what is (and is not) reconstructed.
fn request_preview(
    instructions: Option<&str>,
    input_items: &[Value],
    tools: &[FunctionTool],
) -> Value {
    let api = ExampleApi::from_env().unwrap_or(ExampleApi::ChatCompletions);
    let mut body = serde_json::json!({ "input": input_items });
    if let Some(instructions) = instructions {
        body["instructions"] = Value::String(instructions.to_string());
    }
    if !tools.is_empty() {
        let tools: Vec<Value> = tools
            .iter()
            .map(|tool| match api {
                ExampleApi::Responses => tool.to_function_tool_param(),
                ExampleApi::ChatCompletions => tool.to_chat_tool(),
            })
            .collect();
        body["tools"] = Value::Array(tools);
    }
    body
}

/// Run `action` on the shared stdout narration. The lock is never held across an `await`.
fn narrate(action: impl FnOnce(&mut Narration<Stdout>)) {
    let mut guard = NARRATION.lock().unwrap_or_else(PoisonError::into_inner);
    action(guard.get_or_insert_with(|| Narration::new(Printer::new(""))));
}

/// The narration state machine, independent of where the text goes so tests can capture it.
struct Narration<W: Write> {
    printer: Printer<W>,
    /// The last response asked for tools, so the next response belongs to the next turn.
    after_tools: bool,
}

impl<W: Write> Narration<W> {
    fn new(printer: Printer<W>) -> Self {
        Self {
            printer,
            after_tools: false,
        }
    }

    /// A run starts: a fresh transcript with the user's input.
    fn start(&mut self, user: &str) {
        let _ = self.printer.restart("");
        let _ = self.printer.user(user);
        self.after_tools = false;
    }

    /// Narrate what the model is about to be given: the results of the tools it asked for.
    fn before(&mut self, input: &[Value]) {
        let results = trailing_tool_results(input);
        if results.is_empty() {
            return;
        }
        for result in results {
            let call_id = result["call_id"].as_str().unwrap_or("?");
            let _ = self
                .printer
                .tool_respond("tool", Some(call_id), &result["output"]);
        }
        let _ = self.printer.finish();
    }

    /// Narrate the request body about to be sent (see [`Narrator::raw_request`]).
    fn request(&mut self, body: &Value) {
        let _ = self.printer.request_body(body);
    }

    /// Narrate what the model answered, and `usage` of the call when asked for.
    fn after(&mut self, output: &[Value], agent: &str, usage: Option<&Usage>) {
        if self.after_tools {
            let _ = self.printer.next_turn();
        }
        let _ = self.printer.agent(agent);

        let mut asked_for_tools = false;
        for item in output {
            match item["type"].as_str() {
                Some("reasoning") => {
                    let text = print::item_text(item);
                    if !text.is_empty() {
                        let _ = self.printer.reasoning(&text);
                    }
                }
                Some("message") => {
                    let text = print::item_text(item);
                    if !text.is_empty() {
                        let _ = self.printer.text(&text);
                    }
                }
                Some("function_call") => {
                    let (name, arguments, call_id) = print::tool_call_parts(item);
                    let _ = self.printer.tool_request(&name, Some(&call_id), &arguments);
                    asked_for_tools = true;
                }
                _ => {}
            }
        }
        self.after_tools = asked_for_tools;
        if let Some(usage) = usage {
            let _ = self.printer.usage(&format!(
                "{} in ({} cached), {} out, {} total",
                usage.input_tokens,
                usage.input_tokens_details.cached_tokens,
                usage.output_tokens,
                usage.total_tokens
            ));
        }
        let _ = self.printer.finish();
    }
}

/// The tool results at the end of the input, oldest first: what the previous response asked for.
fn trailing_tool_results(input: &[Value]) -> Vec<&Value> {
    let mut results: Vec<&Value> = input
        .iter()
        .rev()
        .take_while(|item| item["type"] == "function_call_output")
        .collect();
    results.reverse();
    results
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn narration() -> Narration<Vec<u8>> {
        let mut printer = Printer::to(Vec::new(), "");
        printer.without_color();
        Narration::new(printer)
    }

    fn text(narration: Narration<Vec<u8>>) -> String {
        String::from_utf8(narration.printer.into_inner()).expect("utf8")
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn answer(text: &str) -> Value {
        json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
    }

    fn call(name: &str, call_id: &str) -> Value {
        json!({"type": "function_call", "name": name, "call_id": call_id, "arguments": "{}"})
    }

    fn result(call_id: &str, output: &str) -> Value {
        json!({"type": "function_call_output", "call_id": call_id, "output": output})
    }

    fn tokens(input: u64, output: u64) -> Usage {
        let mut usage = Usage::default();
        usage.input_tokens = input;
        usage.output_tokens = output;
        usage.total_tokens = input + output;
        usage
    }

    #[test]
    fn a_plain_run_prints_the_question_then_the_answer() {
        let mut n = narration();
        n.start("hi");
        n.before(&[user("hi")]);
        n.after(&[answer("hello")], "Assistant", None);
        let out = text(n);
        let (user_at, agent_at, answer_at) = (
            out.find("[user]").expect("user"),
            out.find("[agent(Assistant)]").expect("agent"),
            out.find("hello").expect("answer"),
        );
        assert!(user_at < agent_at && agent_at < answer_at, "{out}");
    }

    #[test]
    fn input_that_never_reaches_the_model_is_still_shown() {
        let mut n = narration();
        n.start("blocked words");
        let out = text(n);
        assert!(
            out.contains("[user]") && out.contains("blocked words"),
            "{out}"
        );
    }

    #[test]
    fn a_tool_round_trip_prints_request_then_result_on_one_turn_and_answers_on_the_next() {
        let mut n = narration();
        let asked = user("weather?");
        n.start("weather?");
        n.before(std::slice::from_ref(&asked));
        n.after(&[call("weather", "c1")], "Assistant", None);
        n.before(&[asked, call("weather", "c1"), result("c1", "sunny")]);
        n.after(&[answer("It is sunny.")], "Assistant", None);
        let out = text(n);
        let request = out.find("[1][tool][weather][c1] request").expect("request");
        let respond = out.find("[1][tool][weather][c1] respond").expect("respond");
        assert!(request < respond, "{out}");
        assert!(out.contains("sunny"), "{out}");
        assert!(out.contains("It is sunny."), "{out}");
    }

    #[test]
    fn a_later_run_starts_a_new_transcript() {
        let mut n = narration();
        for _ in 0..2 {
            n.start("hi");
            n.after(&[answer("hello")], "Assistant", None);
        }
        let out = text(n);
        assert_eq!(out.matches("[user]").count(), 2, "{out}");
        assert_eq!(out.matches("[agent(Assistant)]").count(), 2, "{out}");
    }

    #[test]
    fn a_handoff_continues_the_transcript_under_the_next_agent() {
        let mut n = narration();
        let asked = user("invoice?");
        n.start("invoice?");
        n.before(std::slice::from_ref(&asked));
        n.after(&[call("transfer_to_billing", "c1")], "Triage", None);
        n.before(&[
            asked,
            call("transfer_to_billing", "c1"),
            result("c1", "{\"assistant\":\"Billing\"}"),
        ]);
        n.after(&[answer("You owe 10.")], "Billing", None);
        let out = text(n);
        let triage = out.find("[agent(Triage)]").expect("triage header");
        let billing = out.find("[agent(Billing)]").expect("billing header");
        assert!(triage < billing, "{out}");
        assert!(out.find("You owe 10.").expect("answer") > billing, "{out}");
    }

    #[test]
    fn reasoning_is_narrated_before_the_answer() {
        let mut n = narration();
        n.start("why?");
        n.after(
            &[
                json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]}),
                answer("because"),
            ],
            "Assistant",
            None,
        );
        let out = text(n);
        assert!(
            out.find("thinking").expect("reasoning") < out.find("because").expect("answer"),
            "{out}"
        );
    }

    #[test]
    fn usage_is_silent_unless_asked_for() {
        let mut n = narration();
        n.start("hi");
        n.after(&[answer("hello")], "Assistant", None);
        assert!(!text(n).contains("[usage]"));
    }

    #[test]
    fn usage_follows_the_text_of_its_own_turn() {
        let mut n = narration();
        let asked = user("weather?");
        n.start("weather?");
        n.after(&[call("weather", "c1")], "Assistant", Some(&tokens(10, 2)));
        n.before(&[asked, call("weather", "c1"), result("c1", "sunny")]);
        n.after(&[answer("Sunny.")], "Assistant", Some(&tokens(20, 3)));
        let out = text(n);
        let first = out
            .find("[1][usage] 10 in (0 cached), 2 out, 12 total")
            .expect("first");
        let second = out
            .find("[2][usage] 20 in (0 cached), 3 out, 23 total")
            .expect("second");
        assert!(first < second, "{out}");
        assert!(out.find("Sunny.").expect("answer") < second, "{out}");
    }

    #[test]
    fn the_switch_toggles() {
        let narrator = Narrator::new();
        assert!(!narrator.usage.load(Ordering::Relaxed));
        narrator.usage(true);
        assert!(narrator.usage.load(Ordering::Relaxed));
        assert!(!narrator.raw_request.load(Ordering::Relaxed));
        narrator.raw_request(true);
        assert!(narrator.raw_request.load(Ordering::Relaxed));
    }

    #[test]
    fn request_preview_carries_the_wire_tool_schema_including_enum_values() {
        use opai_agents::schemars::JsonSchema;
        use opai_agents::serde::Deserialize;

        #[derive(Deserialize, JsonSchema)]
        #[serde(crate = "opai_agents::serde")]
        #[schemars(crate = "opai_agents::schemars")]
        struct Args {
            room: Room,
        }
        #[derive(Deserialize, JsonSchema)]
        #[serde(crate = "opai_agents::serde", rename_all = "snake_case")]
        #[schemars(crate = "opai_agents::schemars")]
        enum Room {
            Lounge,
            Bedroom,
        }

        let tool = FunctionTool::typed(
            "set_thermostat",
            "Set a room.",
            |_ctx, _args: Args| async move { Ok(Value::Null) },
        );
        let body = request_preview(Some("be brief"), &[user("warm the lounge")], &[tool]);
        assert_eq!(body["instructions"], json!("be brief"));
        assert_eq!(body["input"][0]["content"], json!("warm the lounge"));
        let tools = serde_json::to_string(&body["tools"]).unwrap();
        assert!(tools.contains("\"lounge\""), "{tools}");
        assert!(tools.contains("\"bedroom\""), "{tools}");
        assert!(tools.contains("\"enum\""), "{tools}");
    }
}
