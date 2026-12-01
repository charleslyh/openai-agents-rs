//! Printing a streamed run to the terminal, shared by the streaming examples.
//!
//! [`Printer::feed`] takes each [`StreamEvent`] and prints what a person wants to read in the
//! shared transcript blocks: thinking and answer text as they arrive (a typewriter), with all
//! consecutive deltas of a kind in one block, and a turn's tool calls queued until the tool phase
//! ends so request markers stay together and respond markers stay together. An example keeps only
//! what is its own, such as cancelling after a number of deltas.

use std::io::{self, Write};

use opai_agents::model::wire_events::{self, WireEvent};
use opai_agents::{
    ItemHelpers, OutputOrigin, RunFailure, RunItem, RunItemStreamName, RunResult, RunStatus,
    StreamEvent,
};

use super::items;
use super::print::{self, Section};

/// Prints a stream of events in the shared transcript format and counts what went by.
pub struct Printer<W: Write = io::Stdout> {
    out: print::Printer<W>,
    agent: String,
    /// Whether the current model call's reasoning arrived as deltas (so it is not printed whole).
    streamed_reasoning: bool,
    /// Whether the current model call's answer arrived as deltas (so it is not printed again whole).
    streamed_text: bool,
    /// Whether tool calls get a block of their own.
    show_steps: bool,
    /// Whether a tool call happened since the last answer, so the next turn starts.
    saw_tool: bool,
    /// Characters of thinking seen so far.
    pub reasoning_chars: usize,
    /// Text deltas of the answer seen so far.
    pub text_deltas: usize,
}

impl Printer<io::Stdout> {
    /// Print thinking, answer text and tool calls.
    pub fn new() -> Self {
        Self::with_writer(io::stdout(), true)
    }

    /// Print only the thinking and the answer text.
    pub fn text_only() -> Self {
        Self::with_writer(io::stdout(), false)
    }
}

impl<W: Write> Printer<W> {
    /// Print to any writer, with or without tool-call blocks (useful for tests).
    pub fn with_writer(out: W, show_steps: bool) -> Self {
        Self {
            out: print::Printer::to(out, ""),
            agent: String::new(),
            streamed_reasoning: false,
            streamed_text: false,
            show_steps,
            saw_tool: false,
            reasoning_chars: 0,
            text_deltas: 0,
        }
    }

    /// Print one event. Call it for every event the run yields.
    pub fn feed(&mut self, event: &StreamEvent) -> io::Result<()> {
        match event {
            StreamEvent::RawResponse { data } => match wire_events::parse(data) {
                WireEvent::ReasoningSummaryTextDelta { delta, .. }
                | WireEvent::ReasoningTextDelta { delta, .. } => {
                    self.ensure_agent(None)?;
                    self.advance_turn_if_needed()?;
                    self.out.delta(Section::Reasoning, &delta)?;
                    self.streamed_reasoning = true;
                    self.reasoning_chars += delta.chars().count();
                    Ok(())
                }
                WireEvent::OutputTextDelta { delta, .. } => {
                    self.ensure_agent(None)?;
                    self.advance_turn_if_needed()?;
                    self.out.delta(Section::Text, &delta)?;
                    self.streamed_text = true;
                    self.text_deltas += 1;
                    Ok(())
                }
                _ => Ok(()),
            },
            StreamEvent::AgentUpdated { agent_name } => {
                self.out.finish()?;
                self.agent = agent_name.clone();
                self.out.agent(agent_name)
            }
            StreamEvent::RunItem { name, item } => self.step(name, item),
            StreamEvent::RunCompleted(summary) if self.show_steps => {
                self.out.finish()?;
                self.out.tag_block("end", &describe_end(summary))
            }
            _ => Ok(()),
        }
    }

    /// Close the line the last delta left open. Call it once the stream has ended.
    pub fn finish(&mut self) -> io::Result<()> {
        self.out.finish()
    }

    /// The first model delta after a tool phase belongs to the next turn. Doing this here (not
    /// only on `MessageOutputCreated`) keeps reasoning and text deltas on the same index.
    fn advance_turn_if_needed(&mut self) -> io::Result<()> {
        if self.saw_tool {
            self.out.next_turn()?;
            self.saw_tool = false;
        }
        Ok(())
    }

    fn step(&mut self, name: &RunItemStreamName, item: &RunItem) -> io::Result<()> {
        self.ensure_agent(Some(item.agent_name()))?;
        match name {
            RunItemStreamName::ToolCalled if self.show_steps => {
                let value = item.raw_item();
                let tool = value["name"].as_str().unwrap_or("tool").to_string();
                let call_id = value["call_id"]
                    .as_str()
                    .or_else(|| value["id"].as_str())
                    .unwrap_or("?")
                    .to_string();
                let arguments = value["arguments"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| value["arguments"].to_string());
                self.out.tool_request(&tool, Some(&call_id), &arguments)?;
                self.saw_tool = true;
            }
            RunItemStreamName::ToolOutput if self.show_steps => {
                if let RunItem::ToolCallOutput(output) = item {
                    let value = &output.raw_item;
                    let call_id = value["call_id"]
                        .as_str()
                        .or_else(|| value["id"].as_str())
                        .unwrap_or("?");
                    // The shared printer resolves the real tool name from the request's call_id.
                    self.out
                        .tool_respond("tool", Some(call_id), &output.output)?;
                }
            }
            RunItemStreamName::ReasoningItemCreated => {
                self.advance_turn_if_needed()?;
                // A provider that sends no reasoning deltas hands over the whole item here.
                if !self.streamed_reasoning {
                    let text = items::reasoning_text(item);
                    if !text.is_empty() {
                        self.out.reasoning(&text)?;
                    }
                }
                self.streamed_reasoning = false;
            }
            RunItemStreamName::MessageOutputCreated => {
                self.advance_turn_if_needed()?;
                // A model that does not stream deltas hands over the whole message here.
                if !self.streamed_text {
                    if let RunItem::Message(message) = item {
                        let text = ItemHelpers::text_message_output(message);
                        if !text.is_empty() {
                            self.out.text(&text)?;
                        }
                    }
                }
                // A later model call can still stream.
                self.streamed_text = false;
            }
            _ => {}
        }
        Ok(())
    }

    fn ensure_agent(&mut self, name: Option<&str>) -> io::Result<()> {
        if let Some(name) = name.filter(|name| !name.is_empty()) {
            self.agent = name.to_string();
        }
        if self.agent.is_empty() {
            return Ok(());
        }
        let agent = self.agent.clone();
        self.out.agent(&agent)
    }
}

/// How a run ended, in a few lines: the ending, what is particular to it, and the usage.
fn describe_end(outcome: &Result<RunResult, RunFailure>) -> String {
    match outcome {
        Ok(result) => {
            let status = result.status();
            let mut lines = vec![format!(
                "{} (agent {})",
                status.name(),
                result.last_agent_name
            )];
            match status {
                RunStatus::Completed => {
                    lines.push(match result.output_origin() {
                        OutputOrigin::Message => "answer: the model's message".to_string(),
                        OutputOrigin::ToolResults { call_ids } if call_ids.is_empty() => {
                            "answer: computed from tool results".to_string()
                        }
                        OutputOrigin::ToolResults { call_ids } => {
                            format!("answer: the result of tool call {}", call_ids.join(", "))
                        }
                        _ => "answer: (unknown origin)".to_string(),
                    });
                    if let Some(guardrail) = result.rewritten_by() {
                        lines.push(format!("rewritten by guardrail `{guardrail}`"));
                    }
                }
                RunStatus::Interrupted => {
                    lines.push(format!(
                        "{} tool call(s) wait for approval",
                        result.interruptions.len()
                    ));
                }
                RunStatus::Cancelled => {}
                _ => {}
            }
            let usage = &result.usage;
            lines.push(format!(
                "turns {}, requests {}, tokens {} in / {} out",
                result.turns(),
                usage.requests,
                usage.input_tokens,
                usage.output_tokens
            ));
            lines.join("\n")
        }
        Err(failure) => {
            let usage = &failure.usage;
            format!(
                "failed (agent {})\n{:?}: {}\nturns {}, requests {}, tokens {} in / {} out",
                failure.last_agent_name,
                failure.kind,
                failure.message,
                failure.turns,
                usage.requests,
                usage.input_tokens,
                usage.output_tokens
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use opai_agents::{ReasoningItem, ToolCallItem, ToolCallOutputItem};
    use serde_json::json;

    use super::*;

    fn delta(kind: &str, text: &str) -> StreamEvent {
        StreamEvent::RawResponse {
            data: json!({
                "type": kind, "item_id": "i", "output_index": 0, "content_index": 0,
                "summary_index": 0, "delta": text, "sequence_number": 0
            }),
        }
    }

    #[test]
    fn it_counts_thinking_characters_and_answer_deltas_separately() {
        let mut printer = Printer::text_only();
        for event in [
            delta("response.reasoning_summary_text.delta", "hm"),
            delta("response.reasoning_text.delta", "ok"),
            delta("response.output_text.delta", "a"),
            delta("response.output_text.delta", "b"),
            delta("response.refusal.delta", "ignored"),
        ] {
            printer.feed(&event).unwrap();
        }
        printer.finish().unwrap();
        assert_eq!(printer.reasoning_chars, 4);
        assert_eq!(printer.text_deltas, 2);
    }

    #[test]
    fn a_new_printer_has_counted_nothing() {
        let printer = Printer::new();
        assert_eq!((printer.reasoning_chars, printer.text_deltas), (0, 0));
    }

    fn tool_call(name: &str, id: &str) -> StreamEvent {
        StreamEvent::RunItem {
            name: RunItemStreamName::ToolCalled,
            item: RunItem::ToolCall(ToolCallItem {
                agent_name: "A".into(),
                raw_item: json!({
                    "type": "function_call", "name": name, "call_id": id, "arguments": "{\"x\":1}"
                }),
            }),
        }
    }

    fn tool_output(id: &str) -> StreamEvent {
        StreamEvent::RunItem {
            name: RunItemStreamName::ToolOutput,
            item: RunItem::ToolCallOutput(ToolCallOutputItem {
                agent_name: "A".into(),
                raw_item: json!({ "type": "function_call_output", "call_id": id }),
                output: json!({ "ok": true }),
            }),
        }
    }

    #[test]
    fn parallel_tool_calls_group_requests_then_responds() {
        let mut printer = Printer::with_writer(Vec::new(), true);
        printer.out.without_color();
        printer
            .feed(&StreamEvent::AgentUpdated {
                agent_name: "A".into(),
            })
            .unwrap();
        for event in [
            delta("response.reasoning_summary_text.delta", "thinking"),
            tool_call("one", "1"),
            tool_call("two", "2"),
            tool_output("1"),
            tool_output("2"),
            delta("response.reasoning_summary_text.delta", "relay"),
        ] {
            printer.feed(&event).unwrap();
        }
        printer.finish().unwrap();
        let output = String::from_utf8(printer.out.into_inner()).unwrap();
        assert!(output.contains("[agent(A)]\n"));
        assert_eq!(output.matches("[1][reasoning]").count(), 1);
        assert!(output.contains("[2][reasoning]\n        relay\n"));
        assert_eq!(output.matches("] request\n").count(), 2);
        assert_eq!(output.matches("] respond\n").count(), 2);
        assert!(output.contains("[1][tool][one][1] request\n"));
        assert!(output.contains("[1][tool][two][2] request\n"));
        assert!(
            output.find("[1][tool][two][2] request").unwrap()
                < output.find("[1][tool][one][1] respond").unwrap()
        );
    }

    fn reasoning_item(text: &str) -> StreamEvent {
        StreamEvent::RunItem {
            name: RunItemStreamName::ReasoningItemCreated,
            item: RunItem::Reasoning(ReasoningItem {
                agent_name: "A".into(),
                raw_item: json!({
                    "type": "reasoning",
                    "summary": [{"text": text, "type": "summary_text"}]
                }),
            }),
        }
    }

    #[test]
    fn a_whole_reasoning_item_is_printed_when_no_deltas_arrived() {
        let mut printer = Printer::with_writer(Vec::new(), false);
        printer.out.without_color();
        printer
            .feed(&StreamEvent::AgentUpdated {
                agent_name: "A".into(),
            })
            .unwrap();
        printer.feed(&reasoning_item("think it through")).unwrap();
        printer.finish().unwrap();
        let output = String::from_utf8(printer.out.into_inner()).unwrap();
        assert!(output.contains("[1][reasoning]\n        think it through\n"));
    }

    #[test]
    fn reasoning_deltas_are_not_printed_twice_when_the_item_arrives_whole() {
        let mut printer = Printer::with_writer(Vec::new(), false);
        printer.out.without_color();
        printer
            .feed(&StreamEvent::AgentUpdated {
                agent_name: "A".into(),
            })
            .unwrap();
        printer
            .feed(&delta("response.reasoning_summary_text.delta", "streamed"))
            .unwrap();
        printer.feed(&reasoning_item("streamed")).unwrap();
        printer.finish().unwrap();
        let output = String::from_utf8(printer.out.into_inner()).unwrap();
        assert_eq!(output.matches("[1][reasoning]").count(), 1);
        assert_eq!(output.matches("streamed").count(), 1);
    }
}
