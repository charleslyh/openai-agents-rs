//! Printing a streamed run to the terminal, shared by the streaming examples.
//!
//! [`Printer::feed`] takes each [`StreamEvent`] and prints what a person wants to read in the
//! shared transcript blocks: thinking and answer text as they arrive (a typewriter), plus a block
//! for each agent change and tool call. An example keeps only what is its own, such as cancelling
//! after a number of deltas.

use std::io;

use opai_agents::model::wire_events::{self, WireEvent};
use opai_agents::{ItemHelpers, RunItem, RunItemStreamName, StreamEvent};

use super::fmt::{self, Section};

/// Prints a stream of events in the shared transcript format and counts what went by.
pub struct Printer {
    out: fmt::Printer<io::Stdout>,
    agent: String,
    /// Whether the current model call's answer arrived as deltas (so it is not printed again whole).
    streamed_text: bool,
    /// Whether tool calls get a block of their own.
    show_steps: bool,
    /// Whether a tool call happened since the last answer, so the next turn starts.
    saw_tool: bool,
    last_tool: String,
    last_call_id: String,
    /// Characters of thinking seen so far.
    pub reasoning_chars: usize,
    /// Text deltas of the answer seen so far.
    pub text_deltas: usize,
}

impl Printer {
    /// Print thinking, answer text and tool calls.
    pub fn new() -> Self {
        Self {
            out: fmt::Printer::new(""),
            agent: String::new(),
            streamed_text: false,
            show_steps: true,
            saw_tool: false,
            last_tool: String::new(),
            last_call_id: String::new(),
            reasoning_chars: 0,
            text_deltas: 0,
        }
    }

    /// Print only the thinking and the answer text.
    pub fn text_only() -> Self {
        Self {
            show_steps: false,
            ..Self::new()
        }
    }

    /// Print one event. Call it for every event the run yields.
    pub fn feed(&mut self, event: &StreamEvent) -> io::Result<()> {
        match event {
            StreamEvent::RawResponse { data } => match wire_events::parse(data) {
                WireEvent::ReasoningSummaryTextDelta { delta, .. }
                | WireEvent::ReasoningTextDelta { delta, .. } => {
                    self.ensure_agent(None)?;
                    self.out.delta(Section::Reasoning, &delta)?;
                    self.reasoning_chars += delta.chars().count();
                    Ok(())
                }
                WireEvent::OutputTextDelta { delta, .. } => {
                    self.ensure_agent(None)?;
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
            _ => Ok(()),
        }
    }

    /// Close the line the last delta left open. Call it once the stream has ended.
    pub fn finish(&mut self) -> io::Result<()> {
        self.out.finish()
    }

    fn step(&mut self, name: &RunItemStreamName, item: &RunItem) -> io::Result<()> {
        self.ensure_agent(Some(item.agent_name()))?;
        self.out.finish()?;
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
                self.last_tool = tool;
                self.last_call_id = call_id;
                self.saw_tool = true;
            }
            RunItemStreamName::ToolOutput if self.show_steps => {
                if let RunItem::ToolCallOutput(output) = item {
                    let value = &output.raw_item;
                    let call_id = value["call_id"]
                        .as_str()
                        .or_else(|| value["id"].as_str())
                        .unwrap_or("?");
                    let name = if self.last_call_id == call_id {
                        self.last_tool.clone()
                    } else {
                        "tool".to_string()
                    };
                    self.out.tool_result(&name, Some(call_id), &output.output)?;
                }
            }
            RunItemStreamName::MessageOutputCreated => {
                if self.saw_tool {
                    self.out.next_turn();
                    self.saw_tool = false;
                }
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

#[cfg(test)]
mod tests {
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
}
